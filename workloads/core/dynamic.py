"""Append-only reuse checks, relative to each rewrite's certified snapshot."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import log, sqrt

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Snapshot:
    step: int
    omega: int
    bound: float
    # Positions in the residual Sigma frames are stable until recertification.
    # Known positives/negatives bypass the rule and cannot flip in between.
    outputs: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class FinitePool:
    """External E9 evidence, attached to manager.finite_pool before calling
    incremental_processing on a pre-certified build. Batches include step 0.

    The provider attests to independent uniform splits without replacement
    within fixed source groups and lists ALL complete record IDs used for
    supervision, coresets, fitting, path ranking or candidate scoring across
    the workload. These facts cannot be inferred from a final coreset.
    Each external rule carries external_snapshot_id. Each branch certificate
    includes snapshot_id, the exact scope_ids, B, omega and alpha. A native fit
    scores its entire remaining scope and cannot supply this split.
    """

    snapshot_id: str
    record_id: str
    group_column: str
    batches: tuple[frozenset, ...]
    reference_ids: frozenset
    build_ids: frozenset
    certificates: dict[str, dict]
    uniform_within_group: bool = False


def branch_shift_budget(delta, groups, branch):
    """Match the static budget, including the strictest shared-branch split."""
    fanout = max(len(bs) for bs in groups.values() if branch in bs)
    return float(Fraction(str(delta)) / (2 * len(groups) * fanout))


def check_finite_pool(execution, bounds, groups):
    """Check the original build before maintenance expands any coreset."""
    manager = execution.data_manager
    pool = getattr(manager, "finite_pool", None)
    if pool is None:
        return {}, "no_reference"
    if (
        not isinstance(pool, FinitePool)
        or pool.uniform_within_group is not True
    ):
        return {}, "unverified_sampling"
    try:
        if not pool.snapshot_id or not pool.reference_ids <= pool.batches[0]:
            return {}, "invalid_reference"
        if len(pool.batches) != len(execution.dynamic_setting):
            return {}, "batch_mismatch"
        group_of = {}
        for i, data in enumerate(manager.data_stream):
            if (
                pool.record_id not in data.id_features
                or pool.group_column not in data.base_features
            ):
                return {}, "invalid_source_columns"
            ids = data.df[pool.record_id]
            values = data.df[pool.group_column]
            if (
                ids.isna().any()
                or ids.eq("").any()
                or ids.duplicated().any()
                or values.isna().any()
                or values.eq("").any()
                or set(ids) != pool.batches[i]
                or not pool.batches[i].isdisjoint(group_of)
            ):
                return {}, "batch_mismatch"
            if not pool.build_ids.isdisjoint(
                pool.batches[i] if i else pool.reference_ids
            ):
                return {}, "build_overlap"
            group_of.update(zip(ids, values, strict=True))
        if len(manager.data_stream) != len(pool.batches):
            return {}, "batch_mismatch"

        checks = {}
        for b, query in execution.queries.items():
            core = manager.coresets[b]
            used = core["ldb_data"].df[pool.record_id]
            if not set(used) <= pool.build_ids:
                return {}, "unreported_build_rows"
            if not query.Ps:
                continue
            rule = manager.rewrite_rules[b]
            cert = pool.certificates[b]
            if (
                rule.get("external_snapshot_id") != pool.snapshot_id
                or cert["snapshot_id"] != pool.snapshot_id
            ):
                return {}, "unverified_snapshot"
            alpha = branch_shift_budget(execution.delta, groups, b)
            if not 0 < cert["alpha"] <= alpha or cert["B"] != bounds[b]:
                return {}, "certificate_mismatch"
            counts = []
            for i, batch in enumerate(manager.sigma_satisfied_data):
                record = batch[b]
                frame = record["ldb_data"].df
                rows = frame[pool.record_id]
                if (
                    rows.duplicated().any()
                    or not rows.map(group_of).eq(frame[pool.group_column]).all()
                ):
                    return {}, "scope_mismatch"
                keys = set(rows)
                if i == 0:
                    keys.update(used.iloc[: core["observed_size"]])
                    if keys != cert["scope_ids"] or len(keys) != cert["omega"]:
                        return {}, "scope_mismatch"
                if (
                    len(keys) != record["candidate_size"]
                    or not keys <= pool.batches[i]
                ):
                    return {}, "scope_mismatch"
                if i == 0:
                    keys.intersection_update(pool.reference_ids)
                counts.append(Counter(group_of[key] for key in keys))
            if len(counts) != len(pool.batches):
                return {}, "batch_mismatch"
            if counts[0]:
                checks[b] = (counts, alpha, pool.snapshot_id)
        return checks, "no_reference"
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return {}, "incomplete_evidence"


def transfer_terms(snapshot, step, check, reason):
    """Both one-sided finite-pool tails share the branch's shift budget."""
    conservative = {"u": 1.0, "S": None, "epsilon": None}
    if snapshot.step:
        return {**conservative, "transfer": "refresh_requires_new_reference"}
    if check is None:
        return {**conservative, "transfer": reason}
    counts, alpha, snapshot_id = check
    ref = counts[0]
    added = sum(counts[1 : step + 1], Counter())
    m, k = added.total(), ref.total()
    if not m:
        return {**conservative, "transfer": "no_arrivals"}
    shift = (
        sum(abs(added[g] / m - ref[g] / k) for g in added.keys() | ref.keys())
        / 2
    )
    epsilon = sqrt(log(2 / alpha) / (2 * m)) + sqrt(log(2 / alpha) / (2 * k))
    return {
        "transfer": "finite_pool",
        "snapshot_id": snapshot_id,
        "shift_alpha": alpha,
        "reference_counts": dict(ref),
        "arrival_counts": dict(added),
        "S": shift,
        "epsilon": epsilon,
        "u": min(1.0, snapshot.omega * snapshot.bound / k + shift + epsilon),
    }


def compute_inc_error_certificate(
    snapshot: Snapshot,
    outputs: tuple[np.ndarray, ...],
    omega: int,
    returned: int,
    *,
    u: float = 1.0,
) -> dict:
    """Compare the deployed rule on retained rows. Default to u=1."""
    if (
        not 0 <= snapshot.bound <= 1
        or not 0 <= returned <= omega
        or not 0 <= u <= 1
    ):
        raise ValueError("Invalid certificate or returned count")
    added = omega - snapshot.omega
    retained = outputs[: len(snapshot.outputs)]
    if added < 0 or any(
        old.shape != new.shape
        for old, new in zip(snapshot.outputs, retained, strict=True)
    ):
        raise ValueError("Expected append-only Sigma partitions")
    flips = sum(
        np.count_nonzero(old != new)
        for old, new in zip(snapshot.outputs, retained, strict=True)
    )
    bound = snapshot.bound
    if added or flips:
        bound = min(
            1.0, (snapshot.omega * snapshot.bound + added * u + flips) / omega
        )
    return {
        "anchor_round": snapshot.step,
        "anchor_omega": snapshot.omega,
        "anchor_B": snapshot.bound,
        "omega": omega,
        "added": added,
        "retained_flips": flips,
        "u": u,
        "data_err": added * u / omega if omega else 0.0,
        "pred_err": flips / omega if omega else 0.0,
        "error_certificate": bound,
        "B_new": bound,
        "r": returned / omega if omega else 0.0,
    }


def scope_quality(records, metrics, columns):
    """Exclude prefilter misses only from the scoped calibration metrics."""
    misses = set()
    for rec in records:
        count = rec.get("prefilter_discards", 0)
        if count:
            gold = rec["discarded_labels"].iloc[:count].to_numpy(dtype=bool)
            frame = rec["discarded_data"].iloc[:count]
            misses.update(_key_set(frame.iloc[gold], columns))
    misses.difference_update(metrics["retrieved_data"])
    fp, fn, tp = metrics["FP"], metrics["FN"] - len(misses), metrics["TP"]
    n = metrics["omega"]
    return {
        "scope_error": (fp + fn) / n if n else 0.0,
        "scope_f1": 2 * tp / (2 * tp + fp + fn) if fp + fn else 1.0,
    }


def _key_set(frame, columns):
    if not len(frame):
        return set()
    return set(frame[columns].itertuples(index=False, name=None))


def _compose_query(manager, ucq, step, results, *, post):
    """Conservative error budget for the repository's set-valued UCQs.

    For tuple-preserving set operations, a wrong key needs at least one
    erroneous input tuple. Charge a key affected by arrivals at most once.
    If the answer drops the tuple key, certify the inputs to aggregation.
    """
    branches = ucq.queries
    key = "trans_eval" if post else "pre_refresh_eval"
    predicted = {b: results[b][key]["retrieved_frame"] for b in branches}
    answer = ucq.assembler(predicted)
    columns = next(iter(branches.values())).selected
    if not isinstance(answer, pd.DataFrame) or not set(columns).issubset(
        answer
    ):
        # Count each (branch, tuple) once, even for a shared media ID.
        bound = "post_B" if post else "B_new"
        omega = returned = tp = 0
        errors = wrong = 0.0
        for b in branches:
            n, metrics = results[b]["omega"], results[b][key]
            omega += n
            returned += len(metrics["retrieved_data"])
            tp += metrics["TP"]
            errors += n * results[b][bound]
            wrong += n * metrics["scope_error"]
        return {
            "scope": "pre_aggregation",
            "omega": omega,
            "r": returned / omega if omega else 0.0,
            "B": min(1.0, errors / omega) if omega else 0.0,
            "Err": wrong / omega if omega else 0.0,
            "f1": 2 * tp / (2 * tp + wrong) if wrong else 1.0,
        }
    domain = set()
    touched = set()
    gold = {}
    errors = 0.0
    arrival_errors = 0.0
    for b in branches:
        parts = []
        result = results[b]
        rebuilt = post and result["refreshed"]
        for i, batch in enumerate(manager.sigma_satisfied_data[: step + 1]):
            record = batch[b]
            frame = record["ldb_data"].df
            keys = _key_set(frame, columns)
            domain.update(keys)
            if not rebuilt and i > result["anchor_round"] and branches[b].Ps:
                touched.update(keys)
            parts.append(frame.iloc[record["labels"].to_numpy(dtype=bool)])
            parts.append(record["selected_data"])
        observed = manager.coresets[b]
        annotated = observed["ldb_data"].df.iloc[: observed["observed_size"]]
        domain.update(_key_set(annotated, columns))
        gold[b] = pd.concat(parts, ignore_index=True)
        if rebuilt:
            errors += result["omega"] * result["post_B"]
        else:
            errors += result["anchor_omega"] * result["anchor_B"]
            errors += result["retained_flips"]
            u = result.get("u", 1.0)
            arrival_errors += result.get("added", 0) * (
                result.get("post_u", u) if post else u
            )

    truth = _key_set(ucq.assembler(gold), columns)
    retrieved = _key_set(answer, columns)
    omega = len(domain)
    err = len(truth ^ retrieved) / omega if omega else 0.0
    f1 = 2 * len(truth & retrieved) / (len(truth) + len(retrieved) or 1)
    charge = min(len(touched), arrival_errors)
    return {
        "scope": "composed_keys",
        "columns": columns,
        "omega": omega,
        "r": len(retrieved) / omega if omega else 0.0,
        "charged_arrival_keys": charge,
        "B": min(1.0, (errors + charge) / omega) if omega else 0.0,
        "Err": err,
        "f1": f1 if truth or retrieved else 1.0,
    }


def query_evidence(manager, ucqs, step, results, *, post=False):
    """Single branches certify the full filter, before LIMIT or aggregation."""
    evidence = {}
    for name, ucq in (ucqs or dict.fromkeys(results)).items():
        if ucq is None or len(ucq.queries) == 1:
            result = results[name if ucq is None else next(iter(ucq.queries))]
            metrics = result["trans_eval" if post else "pre_refresh_eval"]
            n = result["omega"]
            info = {
                "scope": "pre_aggregation",
                "omega": n,
                "r": len(metrics["retrieved_data"]) / n if n else 0.0,
                "B": result["post_B" if post else "B_new"],
                "Err": metrics.get("scope_error", metrics["Err"]),
                "f1": metrics.get("scope_f1", metrics["f1"]),
            }
        else:
            info = _compose_query(manager, ucq, step, results, post=post)
        r, bound = info["r"], info["B"]
        info["psi"] = 2 * (r - bound) / (2 * r - bound) if r > bound else 0.0
        info["slack"] = bound - info["Err"]
        evidence[name] = info
    return evidence


def initial_query_evidence(manager, ucqs, evaluations, certificates):
    """Apply the same query composition to a certified static build."""
    columns = {
        b: q.selected for ucq in ucqs.values() for b, q in ucq.queries.items()
    }
    results = {
        b: {
            "omega": metrics["omega"],
            "anchor_omega": metrics["omega"],
            "anchor_round": 0,
            "anchor_B": certificates[b],
            "B_new": certificates[b],
            "retained_flips": 0,
            "pre_refresh_eval": {
                **metrics,
                **scope_quality(
                    [manager.sigma_satisfied_data[0][b]], metrics, columns[b]
                ),
            },
        }
        for b, metrics in evaluations.items()
    }
    return query_evidence(manager, ucqs, 0, results)


def static_calibration(evidence, workload, calibration, tables):
    """Static slack concerns F1. Dynamic transfer uses branch error counts."""
    details = workload.certificate_details
    for name, info in evidence.items():
        query = workload.ucqs[name]
        branches = query.queries
        if len(branches) == 1:
            branch = details[next(iter(branches))]
            u, d = branch["U"], branch["d"]
        elif info["scope"] == "pre_aggregation":
            n = info["omega"]
            u = sum(details[b]["omega"] * details[b]["U"] for b in branches)
            d = sum(details[b]["omega"] * details[b]["d"] for b in branches)
            u, d = (u / n, d / n) if n else (0.0, 0.0)
        else:
            # Sum simultaneous auxiliary bounds in counts. Measure changes
            # after set algebra: a branch flip may leave the answer unchanged.
            keys = info["columns"]
            probe = query.assembler(
                {b: calibration[b]["frame"] for b in branches}
            )
            final = query.assembler({b: tables[b] for b in branches})
            n = info["omega"]
            count = sum(details[b]["omega"] * details[b]["U"] for b in branches)
            u = min(1.0, count / n) if n else 0.0
            flips = _key_set(probe, keys) ^ _key_set(final, keys)
            d = len(flips) / n if n else 0.0
        bound = min(1.0, u + d)
        psi = workload.error_bound(bound, info["r"])
        info.update(U=u, d=d, B=bound, psi=psi, slack=info["f1"] - psi)
