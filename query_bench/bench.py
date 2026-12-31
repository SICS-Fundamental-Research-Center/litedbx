#!/usr/bin/env python3
"""LiteDBX benchmark runner shared by static_query.sh and dynamic_query.sh.

Static (E1-a caliber): every retrieval query is built on its own from the
full data (dynamic_setting=[1.0]) under the default parameters and seed.

Dynamic (E7-a caliber): every query is certified on the first 60% of the
data and then updated in one step to 80% and, independently, to 100%. The
frozen rewrite is reused unless its certified error bound grows by more
than eta; a refresh re-fits the rewrite without new labels.

Each run prints its F1, next to the published value when the reference
files are present, and writes a CSV under exp/results/query_bench/.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import gc
import json
import logging
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Media and the feature store are resolved relative to the repository root.
os.chdir(ROOT)

from data_structure.feature_store import (  # noqa: E402
    DEFAULT_ROOT,
    FeatureStore,
    ResolvePlan,
    StoreLookup,
)
from exp.model_hosting import SERVEM, check_model_running  # noqa: E402
from ldb_engine import LdbEngine  # noqa: E402
from workloads.registry import build_workload  # noqa: E402

REFERENCES = Path(__file__).resolve().parent / "references"
RESULTS = ROOT / "exp" / "results" / "query_bench"
CKPT = ROOT / ".data_ckpt"
STREAM_SEED = 42  # LdbDataManager.STREAM_SEED
START, TARGETS = 0.6, (0.8, 1.0)
GAMMA = {0.6: "0", 0.8: "33%", 1.0: "66%"}
MODELS = {
    "text": "qwen3-30b-fp8",
    "image": "qwen3-vl-30b",
    "audio": "qwen3-omni-30b-awq",
}
# The retrieval queries: workload, native query, paper dataset, paper query,
# modalities, and whether the query belongs to the lite group. The lite group
# is the text-only set; the 19,657-row Cars text query is a whale and is left out.
QUERIES = [
    ("movie", "Q1", "Movie", "Q1", "Text", True),
    ("movie", "Q2", "Movie", "Q2", "Text", True),
    ("animals", "Q7", "Wildlife", "Q1", "Image", False),
    ("animals", "Q3", "Wildlife", "Q2", "Image", False),
    ("animals", "Q4", "Wildlife", "Q3", "Audio", False),
    ("animals", "Q5", "Wildlife", "Q4", "Image+Audio", False),
    ("animals", "Q6", "Wildlife", "Q5", "Image+Audio", False),
    ("animals", "Q8", "Wildlife", "Q6", "Image+Audio", False),
    ("animals", "Q9", "Wildlife", "Q7", "Image+Audio", False),
    ("animals", "Q10", "Wildlife", "Q8", "Image", False),
    ("ecomm", "Q1", "E-Comm.", "Q1", "Text", True),
    ("ecomm", "Q2", "E-Comm.", "Q2", "Image", False),
    ("ecomm", "Q13", "E-Comm.", "Q3", "Text+Image", False),
    ("mmqa", "Q3a", "MMQA", "Q1", "Text", True),
    ("mmqa", "Q3f", "MMQA", "Q2", "Text", True),
    ("mmqa", "Q6a", "MMQA", "Q3", "Text", True),
    ("mmqa", "Q6b", "MMQA", "Q4", "Text", True),
    ("mmqa", "Q6c", "MMQA", "Q5", "Text", True),
    ("medical", "Q1", "Medical", "Q1", "Text", True),
    ("medical", "Q3", "Medical", "Q2", "Image", False),
    ("medical", "Q8", "Medical", "Q3", "Image", False),
    ("medical", "Q9", "Medical", "Q4", "Image", False),
    ("medical", "Q2", "Medical", "Q5", "Audio", False),
    ("medical", "Q6", "Medical", "Q6", "Text+Image+Audio", False),
    ("medical", "Q7", "Medical", "Q7", "Text+Image+Audio", False),
    ("cars", "Q1", "Cars", "Q1", "Text", False),
    ("cars", "Q2", "Cars", "Q2", "Audio", False),
    ("cars", "Q3", "Cars", "Q3", "Image", False),
    ("cars", "Q6", "Cars", "Q4", "Text+Image+Audio", False),
    ("cars", "Q7", "Cars", "Q5", "Text+Image+Audio", False),
    ("cars", "Q8", "Cars", "Q6", "Image", False),
    ("cars", "Q9", "Cars", "Q7", "Image+Audio", False),
]
# Primary-key column of each dataset for the nested split; an unlisted
# dataset falls back to its first id feature.
GROUP_COLUMN = {
    "cars": "car_id",
    "medical": "patient_id",
    "movie": "reviewId",
    "ecomm": "id",
    "animals": "City",
}
REFERENCE_FILES = {"static": "e1a_static_f1.csv", "dynamic": "e7a_dynamic_f1.csv"}
logger = logging.getLogger("query_bench")
# The engine reports through print(); those lines go to the run log.
ENGINE_OUT = open(os.devnull, "w", encoding="utf-8")


class ReadThroughStore(FeatureStore):
    """Feature store that also reads the older stores of the same dataset.

    A cell is identified by its feature fingerprint and row key, so a value
    extracted by an earlier run is reused instead of being asked from a
    model again. New cells are written to the main store only.
    """

    extra_roots: list[Path] = []
    asked = 0
    hit = 0

    def _stored(self, fingerprint: str) -> tuple[dict[str, str], float]:
        values: dict[str, str] = {}
        seconds = 0.0
        for root in (self.root, *self.extra_roots):
            path = root / self.dataset / "data" / fingerprint[:2] / f"{fingerprint}.csv"
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    values.setdefault(row["row_key"], row["value"])
            meta = path.with_name(f"{fingerprint}.meta.json")
            if meta.exists():
                with meta.open(encoding="utf-8") as handle:
                    seconds = max(seconds, float(json.load(handle).get("materialize_seconds_total", 0.0) or 0.0))
        return values, seconds

    def lookup(self, fingerprint: str, row_keys) -> StoreLookup:
        row_keys = list(row_keys)
        stored, seconds = self._stored(fingerprint) if self.enabled else ({}, 0.0)
        ReadThroughStore.asked += len(row_keys)
        ReadThroughStore.hit += sum(key in stored for key in row_keys)
        return StoreLookup(
            fingerprint=fingerprint,
            values={key: stored[key] for key in row_keys if key in stored},
            missing=[key for key in row_keys if key not in stored],
            n_stored_rows=len(stored),
            materialize_seconds_total=seconds,
        )

    def resolve(self, spec, llm_config, is_remote, row_keys) -> ResolvePlan:
        fingerprint = self.feature_fingerprint(spec, llm_config, is_remote)
        if not self.enabled:
            return ResolvePlan(fingerprint=fingerprint, source="new", missing=list(row_keys))
        found = self.lookup(fingerprint, row_keys)
        if not found.n_stored_rows:
            target = self.read_aliases().get(fingerprint)
            if target:
                found = self.lookup(target, row_keys)
        if found.n_stored_rows:
            return ResolvePlan(fingerprint=fingerprint, source="store",
                               values=found.values, missing=found.missing,
                               recovered_seconds=found.recovered_seconds)
        return ResolvePlan(fingerprint=fingerprint, source="new", missing=list(row_keys))


def install_feature_stores(extra: list[str]) -> None:
    """Read every ``feature_store*`` directory of the repository and the extra roots."""
    main = (ROOT / DEFAULT_ROOT).resolve()
    roots = [path for path in sorted(ROOT.glob("feature_store*"))
             if path.is_dir() and path.resolve() != main]
    ReadThroughStore.extra_roots = roots + [Path(item) for item in extra if item]
    FeatureStore.for_data_dir = classmethod(  # type: ignore[method-assign]
        lambda cls, data_dir, root=None: ReadThroughStore(
            root or DEFAULT_ROOT, Path(data_dir).name,
            enabled=os.environ.get("LDB_FEATURE_STORE", "1") != "0")
    )


def nested_pk_order(df, group_col: str, seed: int) -> list[int]:
    """Permutation of row positions: whole PK groups fill each 10% segment
    (first-fit by descending group size, random tie-break); at most one
    group straddles a boundary. Rows are shuffled inside a segment."""
    n = len(df)
    rng = random.Random(seed)
    members: dict[Any, list[int]] = {}
    for pos, key in enumerate(df[group_col].tolist()):
        members.setdefault(key, []).append(pos)
    keys = list(members)
    rng.shuffle(keys)
    rank = {k: i for i, k in enumerate(keys)}
    cuts = [int(n * s) for s in (0.6, 0.7, 0.8, 0.9)] + [n]
    order: list[int] = []
    start = 0
    cap = 0
    pending = list(keys)
    for cut in cuts:
        cap = cut - start
        pending.sort(key=lambda k: (-len(members[k]), rank[k]))
        take, rest = [], []
        for k in pending:
            if len(members[k]) <= cap:
                take.append(k)
                cap -= len(members[k])
            else:
                rest.append(k)
        segment = [p for k in take for p in members[k]]
        if cap > 0 and rest:
            # The largest remaining group straddles the boundary: fill with
            # its head, the tail stays pending for the next segment.
            split = rest[0]
            segment.extend(members[split][:cap])
            members[split] = members[split][cap:]
            cap = 0
        pending = rest
        rng.shuffle(segment)
        order.extend(segment)
        start = cut
    if len(order) != n or cap != 0:
        raise RuntimeError(f"nested split built {len(order)} rows of {n}")
    return order


def read_reference(name: str) -> list[dict[str, str]]:
    """Published F1 values; empty when the optional reference file is absent."""
    path = REFERENCES / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paper_name(dataset: str, query: str) -> str:
    return f"{dataset}{query}" if dataset.endswith(".") else f"{dataset}.{query}"


def select_queries(mode: str, scope: str, only: list[str], datasets: tuple[str, ...] = ()) -> list[dict]:
    """Benchmark queries with their paper F1 when it is known, in sheet order."""
    column = "e1a_f1" if mode == "static" else "e7a_f1"
    published = {
        (ref["workload"], ref["native_query"], float(ref["target"]) if mode == "dynamic" else 1.0): float(ref[column])
        for ref in read_reference(REFERENCE_FILES[mode])
    }
    queries = []
    for workload, native, dataset, query, modality, lite in QUERIES:
        keys = [(workload, native, START), (workload, native, 0.8), (workload, native, 1.0)] \
            if mode == "dynamic" else [(workload, native, 1.0)]
        queries.append({
            "workload": workload, "native": native, "paper": paper_name(dataset, query),
            "modality": modality, "lite": lite,
            "paper_f1": {target: published[key] for key, target in
                         zip(keys, (START, 0.8, 1.0) if mode == "dynamic" else (1.0,), strict=True)
                         if key in published},
        })
    if scope == "lite":
        queries = [row for row in queries if row["lite"]]
    if datasets:
        unknown = sorted(set(datasets) - {row["workload"] for row in queries})
        if unknown:
            raise SystemExit(f"Unknown dataset(s) {unknown}; see --list-queries.")
        queries = [row for row in queries if row["workload"] in datasets]
    if only:
        wanted = {tuple(item.split(":")) for item in only}
        unknown = sorted(wanted - {(workload, native) for workload, native, *_ in QUERIES})
        if unknown:
            raise SystemExit(f"Unknown query/queries {unknown}; see --list-queries.")
        queries = [row for row in queries if (row["workload"], row["native"]) in wanted]
    if not queries:
        raise SystemExit("No query selected; see --list-queries.")
    return queries


def list_queries() -> None:
    print(f"{'dataset':<9}{'query':<7}{'paper name':<14}{'modalities':<18}{'lite group':<11}")
    for workload, native, dataset, query, modality, lite in QUERIES:
        print(f"{workload:<9}{native:<7}{paper_name(dataset, query):<14}{modality:<18}{'yes' if lite else 'no':<11}")
    print("\nSelect with --datasets movie,mmqa and/or --queries movie:Q1,mmqa:Q3a (dataset:query).")


def ucq_name(workload) -> str:
    """Name under which the engine reports the workload's single query.
    Rules are keyed by branch name instead (zebra_img, ...)."""
    names = list(workload.ucqs)
    if len(names) != 1:
        raise ValueError(f"expected one query per workload, got {names}")
    return names[0]


def answer_metrics(payload: dict, name: str) -> dict:
    metrics = payload["ucq_results"][name]["metrics"]
    return {key: metrics.get(key) for key in ("f1", "precision", "recall", "TP", "FP", "FN")}


async def run_static(row: dict, args: argparse.Namespace) -> dict:
    override = {"dynamic_setting": [1.0], "random_seed": args.seed}
    tree = f"query_bench_static{args.tag}/{row['workload']}__{row['native']}"
    workload = build_workload(
        row["workload"], [row["native"]], override,
        exp_group=tree,
        enable_cache=not args.cold,
    )
    workload.data_manager.annotation_ckpt_path = CKPT / tree / "annotation_cache"
    with contextlib.redirect_stdout(ENGINE_OUT):
        payload = await LdbEngine(workload).execute()
    result = answer_metrics(payload, ucq_name(workload))
    best = payload["execution_trace"][max(payload["execution_trace"])]
    result["rule"] = {
        branch: [list(map(str, conjunction)) for conjunction in rules]
        for branch, rules in best["rules"].items()
    }
    result["labels"] = {
        branch: int(record["observed_size"])
        for branch, record in workload.data_manager.coresets.items()
    }
    return result


def set_shared_checkpoint(workload, row: dict, tag: str = "") -> None:
    """Both targets of a query start from the same 60% build."""
    shared = CKPT / f"query_bench_dynamic{tag}/{row['workload']}__{row['native']}"
    unused = workload.CKPT_path
    workload.CKPT_path = shared
    workload.data_manager.set_ckpt_path(shared)
    workload.data_manager.annotation_ckpt_path = shared / "annotation_cache"
    workload._ensure_query_ckpts()
    workload._init_components()
    # The constructor already made the per-target directory; drop it if it stayed empty.
    stop = shared.parent
    while unused != stop and unused.is_dir() and not any(unused.iterdir()):
        unused.rmdir()
        unused = unused.parent


async def run_dynamic(row: dict, args: argparse.Namespace) -> dict:
    result: dict[str, Any] = {"steps": {}}
    for target in TARGETS:
        override = {
            "dynamic_setting": [START, target],
            "random_seed": args.seed,
            "eta": args.eta,
            "refresh_labels": "reuse",
        }
        workload = build_workload(
            row["workload"], [row["native"]], override,
            exp_group=f"query_bench_dynamic{args.tag}",
            enable_cache=not args.cold,
        )
        set_shared_checkpoint(workload, row, args.tag)
        if not args.engine_split:
            manager = workload.data_manager
            base = manager.complete_dataset
            column = GROUP_COLUMN.get(row["workload"]) or base.id_features[0]
            manager.stream_order = nested_pk_order(base.df, column, STREAM_SEED)
        with contextlib.redirect_stdout(ENGINE_OUT):
            payload = await LdbEngine(workload).execute()
        name = ucq_name(workload)
        (event,) = payload["incremental_results"]
        step = {
            "initial_f1": event["initial"][name].get("answer_f1"),
            "frozen_f1": event["pre_refresh"][name].get("answer_f1"),
            "f1": event["post_refresh"][name].get("answer_f1"),
            "B0": event["initial"][name]["B"],
            "B_new": event["pre_refresh"][name]["B"],
            "refreshed": name in event["refreshed_queries"],
        }
        final = answer_metrics(payload, name)
        step.update({key: final[key] for key in ("precision", "recall", "TP", "FP", "FN")})
        result["steps"][target] = step
        workload.llm_client = None
        del workload
        gc.collect()
    return result


async def run_query(row: dict, args: argparse.Namespace) -> dict:
    started = time.time()
    try:
        detail = await (run_static(row, args) if args.mode == "static"
                        else run_dynamic(row, args))
        return {"status": "ok", "seconds": round(time.time() - started, 1), **detail}
    except Exception as exc:  # noqa: BLE001 - one failing query must not stop the run
        logger.exception("query %s failed", row["paper"])
        return {"status": "error", "seconds": round(time.time() - started, 1),
                "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def fmt(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def paper(value: Any, width: int = 0, digits: int = 2) -> str:
    """Published F1, or n/a; padded to ``width`` on the right."""
    text = "n/a" if value is None else f"{value:.{digits}f}"
    return f"{text:<{width}}" if width else text


def report_static(rows: list[dict], results: list[dict]) -> list[dict]:
    out = []
    print(f"\n{'query':<14}{'modality':<18}{'F1 (run)':>10}{'F1 (E1-a)':>13}{'diff':>9}  status")
    for row, result in zip(rows, results, strict=True):
        published = row["paper_f1"].get(1.0)
        f1 = result.get("f1")
        diff = None if f1 is None or published is None else f1 - published
        status = "ok" if result["status"] == "ok" else f"ERROR {result['error'][:80]}"
        print(f"{row['paper']:<14}{row['modality']:<18}{fmt(f1):>10} {paper(published, 12)}"
              f"{fmt(diff, 2):>9}  {status}")
        out.append({"query": row["paper"], "modality": row["modality"], "workload": row["workload"],
                    "native_query": row["native"], "f1": f1, "paper_f1": published, "diff": diff,
                    "status": result["status"], "seconds": result["seconds"], "error": result.get("error", ""),
                    "precision": result.get("precision"), "recall": result.get("recall"),
                    "labels": json.dumps(result.get("labels", {})), "rule": json.dumps(result.get("rule", {}))})
    return out


def report_dynamic(rows: list[dict], results: list[dict]) -> list[dict]:
    out = []
    print(f"\n{'query':<14}{'gamma 0: run / E7-a':<20}{'gamma 33%: run / E7-a':<26}"
          f"{'gamma 66%: run / E7-a':<26}{'refresh (B0 -> B_new, eta)':<34}status")
    for row, result in zip(rows, results, strict=True):
        if result["status"] != "ok":
            print(f"{row['paper']:<14}ERROR {result['error'][:120]}")
            out.append({"query": row["paper"], "workload": row["workload"], "native_query": row["native"],
                        "status": "error", "error": result["error"], "seconds": result["seconds"]})
            continue
        cells, refresh, record = [], [], {"query": row["paper"], "workload": row["workload"],
                                          "native_query": row["native"], "status": "ok",
                                          "seconds": result["seconds"]}
        first = result["steps"][TARGETS[0]]
        record["initial_f1"] = first["initial_f1"]
        record["initial_paper_f1"] = row["paper_f1"].get(START)
        cells.append(f"{fmt(first['initial_f1'], 2):>7} / {paper(row['paper_f1'].get(START), 9)}  ")
        for target in TARGETS:
            step = result["steps"][target]
            published = row["paper_f1"].get(target)
            diff = None if step["f1"] is None or published is None else step["f1"] - published
            gamma = GAMMA[target]
            record[f"f1_{gamma}"] = step["f1"]
            record[f"paper_f1_{gamma}"] = published
            record[f"diff_{gamma}"] = diff
            record[f"refreshed_{gamma}"] = step["refreshed"]
            record[f"B0_{gamma}"] = step["B0"]
            record[f"B_new_{gamma}"] = step["B_new"]
            cells.append(f"{fmt(step['f1'], 2):>8} / {paper(published, 13)}")
            refresh.append(f"{gamma}: {'yes' if step['refreshed'] else 'no'} "
                           f"({step['B0']:.3f} -> {step['B_new']:.3f})")
        print(f"{row['paper']:<14}{''.join(cells):<66}{'; '.join(refresh):<34}ok")
        out.append(record)
    return out


def summarize(rows: list[dict], results: list[dict], mode: str) -> None:
    targets = (1.0,) if mode == "static" else TARGETS
    diffs: list[float] = []
    per_dataset: dict[str, list[float]] = {}
    compared = 0
    for row, result in zip(rows, results, strict=True):
        if result["status"] != "ok":
            continue
        for target in targets:
            compared += 1
            f1 = result.get("f1") if mode == "static" else result["steps"][target]["f1"]
            published = row["paper_f1"].get(target)
            if f1 is None or published is None:
                continue
            diffs.append(f1 - published)
            per_dataset.setdefault(row["paper"].split(".Q")[0], []).append(f1 - published)
    if not diffs:
        print(f"\n{compared} value(s) run. No published value to compare against "
              f"(put {REFERENCE_FILES[mode]} into query_bench/references/ to get the difference).")
        return
    absolute = [abs(value) for value in diffs]
    print(f"\nRun minus paper, counting unit = query x target ({len(diffs)} of {compared} values have a "
          f"published number): mean {sum(diffs) / len(diffs):+.4f}, mean |diff| {sum(absolute) / len(absolute):.4f}, "
          f"max |diff| {max(absolute):.4f}, within 0.05: {sum(a <= 0.05 for a in absolute)}/{len(absolute)}")
    for dataset, values in per_dataset.items():
        print(f"  {dataset:<10} n={len(values):<3} mean diff {sum(values) / len(values):+.4f}")


def stop_models() -> None:
    for key in dict.fromkeys((*MODELS.values(), "qwen3-omni-30b-w4a16")):
        if check_model_running(key):
            subprocess.run(["bash", str(SERVEM), "stop", key], check=False, cwd=ROOT)
            print(f"Stopped {key}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("static", "dynamic"))
    parser.add_argument("--scope", choices=("lite", "full"),
                        help="lite: the text-only retrieval queries (fastest, one local model); "
                             "full: every retrieval query.")
    parser.add_argument("--datasets", default="",
                        help="Comma-separated datasets to run, e.g. movie,mmqa. See --list-queries.")
    parser.add_argument("--queries", default="",
                        help="Comma-separated subset, e.g. movie:Q1,mmqa:Q3a (dataset:native query). "
                             "See --list-queries.")
    parser.add_argument("--list-queries", action="store_true",
                        help="Print the available datasets and queries and exit.")
    parser.add_argument("--seed", type=int, default=106)
    parser.add_argument("--tag", default="",
                        help="Suffix of the checkpoint directories and result files; a new tag is a "
                             "fresh (cold) build.")
    parser.add_argument("--cold", action="store_true",
                        help="Ignore every checkpoint: a fresh build even for a repeated query.")
    parser.add_argument("--gpus", default="",
                        help="GPU pool for the local models, e.g. 2,3 (default: servem.sh picks).")
    parser.add_argument("--eta", type=float, default=0.2,
                        help="Dynamic only: refresh when the certified bound grows by more than this.")
    parser.add_argument("--engine-split", action="store_true",
                        help="Dynamic only: use the engine's seeded row shuffle instead of the nested PK split.")
    parser.add_argument("--feature-stores", default="",
                        help="Colon-separated extra feature-store roots to read (besides the "
                             "repository's feature_store* directories).")
    parser.add_argument("--keep-models", action="store_true",
                        help="Leave the local models served after the run.")
    return parser


async def amain(args: argparse.Namespace) -> None:
    if not args.mode or not args.scope:
        raise SystemExit("--mode and --scope are required (see --help).")
    if args.gpus:
        os.environ["SERVEM_GPU_POOL"] = args.gpus
        os.environ["GPU_POOL_OVERRIDE"] = args.gpus
    os.environ.setdefault("SERVEM_EAGER", "1")
    os.environ.pop("LDB_FORCE_REUSE", None)
    os.environ.pop("LDB_REFRESH_LABELS", None)
    os.environ.pop("LDB_CHAMPION_GATE", None)
    install_feature_stores([item for item in args.feature_stores.split(":") if item])
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    run = f"{args.mode}_{args.scope}{args.tag}_{stamp}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "logs" / f"{run}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(log_path)],
                        format="%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s")
    global ENGINE_OUT
    ENGINE_OUT = log_path.open("a", encoding="utf-8", buffering=1)
    datasets = tuple(item for item in args.datasets.split(",") if item)
    rows = select_queries(args.mode, args.scope, [item for item in args.queries.split(",") if item], datasets)
    print(f"LiteDBX {args.mode} benchmark, scope={args.scope}, seed={args.seed}, "
          f"{len(rows)} queries. Engine log: {log_path}")
    results = []
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['paper']} ({row['workload']}:{row['native']}) ...", flush=True)
        result = await run_query(row, args)
        results.append(result)
        if result["status"] == "ok":
            if args.mode == "static":
                print(f"    F1 = {fmt(result['f1'])}   (E1-a: {paper(row['paper_f1'].get(1.0))})   "
                      f"{result['seconds']} s", flush=True)
            else:
                steps = result["steps"]
                print("    F1: 60% {}  | 80% {} (E7-a {})  | 100% {} (E7-a {})   {} s".format(
                    fmt(steps[TARGETS[0]]["initial_f1"]), fmt(steps[0.8]["f1"]), paper(row["paper_f1"].get(0.8)),
                    fmt(steps[1.0]["f1"]), paper(row["paper_f1"].get(1.0)), result["seconds"]), flush=True)
        else:
            print(f"    ERROR {result['error']}", flush=True)
    out = report_static(rows, results) if args.mode == "static" else report_dynamic(rows, results)
    summarize(rows, results, args.mode)
    csv_path = RESULTS / f"{run}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]) if out else [])
        writer.writeheader()
        writer.writerows(out)
    if ReadThroughStore.asked:
        reused = 100 * ReadThroughStore.hit / ReadThroughStore.asked
        print(f"\nFeature store: {ReadThroughStore.hit} of {ReadThroughStore.asked} requested cells "
              f"were reused ({reused:.1f}%); the rest went to a model.")
    print(f"\nResults written to {csv_path}")
    if not args.keep_models:
        stop_models()


def main() -> None:
    args = build_parser().parse_args()
    if args.list_queries:
        list_queries()
        return
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
