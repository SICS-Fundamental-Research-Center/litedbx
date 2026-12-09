"""Global feature store: cross-run, cross-query reuse of materialized features.

A materialized feature value is a pure function of (PopulationSpec, the row's
source-column content, model & inference config) -- ``LdbData.sem_map`` passes
no query or frame context. Values are therefore keyed by
(dataset, feature fingerprint, row key) and reusable across queries and runs.

v1 scope (user order 2026-12-03, "simple and reliable"):
- EXACT fingerprint reuse only. The fingerprint covers the full spec dump
  (incl. prompt) + model config + inference params, so a hit means the very
  same computation. No automatic semantic alignment; near-duplicate features
  with different prompts require a MANUAL alias entry in the dataset config.
- Strict row-ID verification: row keys join the dataset's id_features; a
  dataset without id columns falls back to a content hash (loudly disclosed
  in the config).
- Storage (repo root, gitignored):
      feature_store/<dataset>/config.yaml            index + manual aliases
      feature_store/<dataset>/data/<fp[:2]>/<fp>.csv         row_key,value
      feature_store/<dataset>/data/<fp[:2]>/<fp>.meta.json   spec/model/cost
- Cost accounting: every record accumulates materialize seconds (and LLM
  usage when provided); lookups report proportionally attributed
  ``recovered_seconds`` so a warm run can state what it did not pay.
- Safety rails: keep-first on value conflicts (counted, warned, never
  silently overwritten), atomic writes under per-fingerprint locks,
  env kill switch ``LDB_FEATURE_STORE=0``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

from .llm_resp_templates import PopulationSpec

logger = logging.getLogger(__name__)

# Parity with FEATURE_MATERIALIZATION_SCHEMA in ldb_data.py (= 1). Duplicated
# here to avoid a circular import; bump both together.
_FEATURE_STORE_SCHEMA = 1

DEFAULT_ROOT = Path("feature_store")
_KEY_SEPARATOR = "\x1f"
_LOCK_STALE_SECONDS = 600.0
_LOCK_TIMEOUT_SECONDS = 30.0

_CONFIG_HEADER = (
    "# Feature store index for dataset '{dataset}'.\n"
    "# aliases is a MANUAL fingerprint->fingerprint map for verified\n"
    "# semantic equivalents (v1 has NO automatic alignment). Runtime\n"
    "# regenerates the features index but never touches aliases.\n"
)


def _model_identity_payload(llm_config: dict, is_remote: bool) -> dict:
    """The exact model/inference slice the frame-level context key uses."""
    model_key = "REMOTE_MODELS" if is_remote else "LOCAL_MODELS"
    return {
        "models": llm_config.get(model_key, {}),
        "inference": {
            key: llm_config.get(key)
            for key in (
                "max_tokens",
                "top_p",
                "temperature",
                "random_seed",
            )
        },
    }


def _sha1(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def cast_value(value: Any, feature_type: str) -> Any:
    """Cast a stored string (or fresh native/numpy scalar) to the type."""
    if value is None or value == "":
        return None
    text = value if isinstance(value, str) else str(value)
    if feature_type == "bool":
        return text.strip() in ("True", "true", "1")
    if feature_type == "int":
        return int(float(text))
    if feature_type == "float":
        return float(text)
    return text


def row_keys_for(
    df: pd.DataFrame, id_features: list[str], base_features: list[str]
) -> pd.Series:
    """Stable per-row keys: id-column join, or a base-row hash fallback."""
    if len(df) == 0:
        # Empty frames are routine (e.g. a fully-selected sigma rowset).
        # pandas' .agg(..., axis=1) on an empty frame returns the COLUMN
        # NAMES as values -- an explicit empty Series avoids that trap.
        return pd.Series([], index=df.index, dtype=object)
    id_cols = [c for c in id_features if c in df.columns]
    if id_cols:
        return df[id_cols].astype(str).agg(_KEY_SEPARATOR.join, axis=1)
    cols = [c for c in base_features if c in df.columns] or list(df.columns)
    joined = df[cols].astype(str).agg(_KEY_SEPARATOR.join, axis=1)
    return pd.Series(
        [hashlib.sha1(text.encode("utf-8")).hexdigest() for text in joined],
        index=df.index,
    )


@dataclass
class StoreLookup:
    """Result of one fingerprint lookup."""

    fingerprint: str
    values: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    n_stored_rows: int = 0
    materialize_seconds_total: float = 0.0

    @property
    def recovered_seconds(self) -> float:
        if self.n_stored_rows <= 0:
            return 0.0
        return (
            self.materialize_seconds_total * len(self.values) / self.n_stored_rows
        )


@dataclass
class ResolvePlan:
    """Per-spec plan from resolve(): where the values come from."""

    fingerprint: str
    source: str  # "store" | "alias" | "new"
    values: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    recovered_seconds: float = 0.0


class _FeatureLock:
    """Exclusive lock file with stale breaking (best-effort, no fcntl)."""

    def __init__(self, path: Path):
        self.path = path
        self.held = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                self.held = True
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                    if age > _LOCK_STALE_SECONDS:
                        logger.warning(
                            "Breaking stale feature-store lock %s", self.path
                        )
                        self.path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    logger.warning(
                        "Lock timeout on %s; proceeding without lock", self.path
                    )
                    return self
                time.sleep(0.05)

    def __exit__(self, *exc):
        if self.held:
            self.path.unlink(missing_ok=True)
        return False


class FeatureStore:
    """Row-level store of materialized feature columns, scoped by dataset.

    The dataset key is the data-directory basename (one store per base
    table); ``FeatureStore.for_data_dir`` derives it so every construction
    path agrees.
    """

    def __init__(self, root: Path | str, dataset: str, enabled: bool = True):
        self.root = Path(root)
        self.dataset = dataset
        self.enabled = enabled

    @classmethod
    def for_data_dir(
        cls, data_dir: str | Path, root: Path | str | None = None
    ) -> "FeatureStore":
        """Build the store handle for a dataset directory (env kill switch)."""
        enabled = os.environ.get("LDB_FEATURE_STORE", "1") != "0"
        return cls(
            root or DEFAULT_ROOT, Path(data_dir).name, enabled=enabled
        )

    # -- fingerprints --------------------------------------------------------

    @staticmethod
    def feature_fingerprint(
        spec: PopulationSpec, llm_config: dict, is_remote: bool
    ) -> str:
        """Same payload family as the frame-level context key, single spec."""
        payload = {
            "schema": _FEATURE_STORE_SCHEMA,
            "features": [spec.model_dump()],
        }
        payload.update(_model_identity_payload(llm_config, is_remote))
        return _sha1(payload)

    @staticmethod
    def model_identity(llm_config: dict, is_remote: bool) -> str:
        return _sha1(_model_identity_payload(llm_config, is_remote))

    # -- paths ---------------------------------------------------------------

    def _dataset_dir(self) -> Path:
        return self.root / self.dataset

    def _data_dir(self) -> Path:
        return self._dataset_dir() / "data"

    def _values_path(self, fingerprint: str) -> Path:
        return self._data_dir() / fingerprint[:2] / f"{fingerprint}.csv"

    def _meta_path(self, fingerprint: str) -> Path:
        return self._data_dir() / fingerprint[:2] / f"{fingerprint}.meta.json"

    def _config_path(self) -> Path:
        return self._dataset_dir() / "config.yaml"

    # -- core IO ---------------------------------------------------------------

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _read_values(self, fingerprint: str) -> dict[str, str]:
        path = self._values_path(fingerprint)
        if not path.exists():
            return {}
        with path.open(encoding="utf-8", newline="") as handle:
            return {
                row["row_key"]: row["value"] for row in csv.DictReader(handle)
            }

    def _read_meta(self, fingerprint: str) -> dict:
        path = self._meta_path(fingerprint)
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    # -- public API ------------------------------------------------------------

    def lookup(self, fingerprint: str, row_keys: Sequence[str]) -> StoreLookup:
        """Strict-ID lookup: values only for row keys the store actually has."""
        stored = self._read_values(fingerprint) if self.enabled else {}
        meta = self._read_meta(fingerprint)
        return StoreLookup(
            fingerprint=fingerprint,
            values={k: stored[k] for k in row_keys if k in stored},
            missing=[k for k in row_keys if k not in stored],
            n_stored_rows=len(stored),
            materialize_seconds_total=meta.get(
                "materialize_seconds_total", 0.0
            ),
        )

    def resolve(
        self,
        spec: PopulationSpec,
        llm_config: dict,
        is_remote: bool,
        row_keys: Sequence[str],
    ) -> ResolvePlan:
        """Exact fingerprint, then manual alias, else materialize-new."""
        fingerprint = self.feature_fingerprint(spec, llm_config, is_remote)
        if not self.enabled:
            return ResolvePlan(
                fingerprint=fingerprint,
                source="new",
                missing=list(row_keys),
            )
        if self._values_path(fingerprint).exists():
            hit = self.lookup(fingerprint, row_keys)
            return ResolvePlan(
                fingerprint=fingerprint,
                source="store",
                values=hit.values,
                missing=hit.missing,
                recovered_seconds=hit.recovered_seconds,
            )
        target = self.read_aliases().get(fingerprint)
        if target and self._values_path(target).exists():
            hit = self.lookup(target, row_keys)
            return ResolvePlan(
                fingerprint=target,
                source="alias",
                values=hit.values,
                missing=hit.missing,
                recovered_seconds=hit.recovered_seconds,
            )
        return ResolvePlan(
            fingerprint=fingerprint, source="new", missing=list(row_keys)
        )

    def record(  # pylint: disable=too-many-arguments
        self,
        fingerprint: str,
        spec: PopulationSpec,
        llm_config: dict,
        is_remote: bool,
        values: dict[str, Any],
        seconds: float,
        cost: dict | None = None,
        basis: str = "measured",
        provenance: str | None = None,
    ) -> None:
        """Merge freshly materialized (or imported) row values into the store."""
        if not self.enabled:
            return
        values_path = self._values_path(fingerprint)
        with _FeatureLock(values_path.with_suffix(".lock")):
            stored = self._read_values(fingerprint)
            conflicts = 0
            for key, value in values.items():
                text = str(value)
                if key in stored and stored[key] != text:
                    conflicts += 1
                    logger.warning(
                        "FeatureStore conflict on %s/%s: kept %r over %r",
                        fingerprint[:12],
                        key,
                        stored[key],
                        text,
                    )
                    continue
                stored[key] = text
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            writer.writerow(["row_key", "value"])
            writer.writerows(sorted(stored.items()))
            self._atomic_write(values_path, buffer.getvalue())

            meta = self._read_meta(fingerprint)
            old_cost = meta.get("llm_cost_total") or {}
            new_cost = cost or {}
            merged_cost = {
                k: old_cost.get(k, 0) + new_cost.get(k, 0)
                for k in set(old_cost) | set(new_cost)
            }
            meta.update(
                {
                    "fingerprint": fingerprint,
                    "spec": spec.model_dump(),
                    "model_identity": self.model_identity(
                        llm_config, is_remote
                    ),
                    "models": _model_identity_payload(llm_config, is_remote)[
                        "models"
                    ],
                    "is_remote": is_remote,
                    "n_rows": len(stored),
                    "materialize_seconds_total": meta.get(
                        "materialize_seconds_total", 0.0
                    )
                    + float(seconds),
                    "llm_cost_total": merged_cost,
                    "conflicts": meta.get("conflicts", 0) + conflicts,
                    "basis": meta.get("basis") or basis,
                    "provenance": meta.get("provenance") or provenance,
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            self._atomic_write(
                self._meta_path(fingerprint),
                json.dumps(meta, indent=2, default=str),
            )
        self.rebuild_config()

    # -- dataset config (index + manual aliases) ------------------------------

    def read_aliases(self) -> dict[str, str]:
        path = self._config_path()
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        aliases = data.get("aliases") or {}
        return {str(k): str(v) for k, v in aliases.items()}

    def list_features(self) -> list[dict]:
        """Index entries for every stored fingerprint, config-order stable."""
        entries = []
        if not self._data_dir().exists():
            return entries
        for meta_path in sorted(self._data_dir().glob("*/*.meta.json")):
            meta = self._read_meta(meta_path.stem.removesuffix(".meta"))
            spec = meta.get("spec") or {}
            seconds = meta.get("materialize_seconds_total", 0.0)
            rows = meta.get("n_rows", 0)
            entries.append(
                {
                    "name": spec.get("target_col"),
                    "desc": spec.get("prompt"),
                    "feature_type": spec.get("feature_type"),
                    "source_col": spec.get("source_col"),
                    "source_modality": spec.get("source_modality"),
                    "model": {
                        "is_remote": meta.get("is_remote"),
                        "identity": meta.get("model_identity"),
                        "models": meta.get("models"),
                    },
                    "rows": rows,
                    "conflicts": meta.get("conflicts", 0),
                    "materialize": {
                        "seconds_total": round(seconds, 2),
                        "seconds_per_row": (
                            round(seconds / rows, 4) if rows else None
                        ),
                        "llm_cost_total": meta.get("llm_cost_total") or {},
                        "basis": meta.get("basis", "measured"),
                        "provenance": meta.get("provenance"),
                    },
                    "fingerprint": meta.get("fingerprint")
                    or meta_path.stem.removesuffix(".meta"),
                }
            )
        return entries

    def rebuild_config(self) -> None:
        """Regenerate the config index; the manual aliases block is preserved."""
        aliases = self.read_aliases()
        config = {
            "dataset": self.dataset,
            "aliases": aliases,
            "features": self.list_features(),
        }
        self._atomic_write(
            self._config_path(),
            _CONFIG_HEADER.format(dataset=self.dataset)
            + yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        )


if __name__ == "__main__":
    # Manual smoke test (never delete; runs offline, no LLM calls).
    import shutil as _shutil

    root = Path("feature_store_selftest")
    if root.exists():
        _shutil.rmtree(root)

    cfg = {
        "LOCAL_MODELS": {"text": "m1", "image": "m1"},
        "REMOTE_MODELS": {"text": "r1"},
        "max_tokens": 512,
        "top_p": 0.9,
        "temperature": 0.0,
        "random_seed": 42,
    }
    spec_a = PopulationSpec(
        source_col="review_text",
        source_modality="Text",
        target_col="has_zebra",
        prompt="Is the review about a zebra?",
        feature_type="bool",
    )

    store = FeatureStore(root, "animals")
    fp_a = store.feature_fingerprint(spec_a, cfg, is_remote=False)

    # 1. record + strict-ID partial lookup + cost attribution
    store.record(
        fp_a, spec_a, cfg, False,
        {"r1": "True", "r2": "False", "r3": "True"}, seconds=30.0,
        provenance="selftest",
    )
    hit = store.lookup(fp_a, ["r1", "r2", "r4"])
    assert hit.values == {"r1": "True", "r2": "False"}
    assert hit.missing == ["r4"]
    assert hit.n_stored_rows == 3
    assert abs(hit.recovered_seconds - 30.0 * 2 / 3) < 1e-9
    print("1. record + strict-ID partial lookup + cost attribution: OK")

    # 2. fingerprint sensitivity: spec / model / inference / remote
    cfg2 = dict(cfg)
    cfg2["temperature"] = 0.1
    assert store.feature_fingerprint(spec_a, cfg2, False) != fp_a
    assert store.feature_fingerprint(spec_a, cfg, True) != fp_a
    spec_b = PopulationSpec(
        source_col="review_text", source_modality="Text",
        target_col="has_zebra", prompt="Mentions a zebra?", feature_type="bool",
    )
    assert store.feature_fingerprint(spec_b, cfg, False) != fp_a
    print("2. fingerprint sensitivity (spec/model/inference/remote): OK")

    # 3. resolve: exact store hit
    plan = store.resolve(spec_a, cfg, False, ["r1", "r3", "r9"])
    assert plan.source == "store" and plan.fingerprint == fp_a
    assert plan.values == {"r1": "True", "r3": "True"}
    assert plan.missing == ["r9"]
    print("3. resolve exact hit + row-level coverage: OK")

    # 4. resolve: no hit -> new (renamed/re-prompted feature)
    plan = store.resolve(spec_b, cfg, False, ["r1"])
    assert plan.source == "new"
    fp_b = plan.fingerprint
    print("4. resolve miss -> materialize-new (no auto alignment): OK")

    # 5. manual alias: config entry fp_c -> fp_a for a never-recorded spec_c
    spec_c = PopulationSpec(
        source_col="review_text", source_modality="Text",
        target_col="zebra_mentioned", prompt="Zebra mentioned anywhere?",
        feature_type="bool",
    )
    fp_c = store.feature_fingerprint(spec_c, cfg, False)
    assert store.resolve(spec_c, cfg, False, ["r1"]).source == "new"
    data = yaml.safe_load(store._config_path().read_text(encoding="utf-8"))
    data["aliases"] = {fp_c: fp_a}  # emulate a manual config edit
    store._atomic_write(
        store._config_path(),
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    )
    plan = store.resolve(spec_c, cfg, False, ["r1", "r3", "r8"])
    assert plan.source == "alias" and plan.fingerprint == fp_a
    assert plan.values == {"r1": "True", "r3": "True"}
    print("5. manual alias resolves to stored fingerprint: OK")

    # 6. alias to a missing fingerprint falls back to new
    data["aliases"] = {fp_c: "deadbeef" * 5}
    store._atomic_write(
        store._config_path(),
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    )
    assert store.resolve(spec_c, cfg, False, ["r1"]).source == "new"
    print("6. dangling alias -> safe fallback to new: OK")

    # 7. rebuild_config preserves manual aliases
    data["aliases"] = {fp_c: fp_a}
    store._atomic_write(
        store._config_path(),
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    )
    store.rebuild_config()
    assert store.read_aliases() == {fp_c: fp_a}
    cfg_data = yaml.safe_load(store._config_path().read_text(encoding="utf-8"))
    names = [f["name"] for f in cfg_data["features"]]
    assert "has_zebra" in names
    entry = cfg_data["features"][0]
    assert entry["desc"].startswith("Is the review")
    assert entry["materialize"]["provenance"] == "selftest"
    print("7. config rebuild (index + preserved aliases): OK")

    # 8. conflict keep-first + counter
    store.record(fp_a, spec_a, cfg, False, {"r1": "False"}, seconds=1.0)
    assert store.lookup(fp_a, ["r1"]).values["r1"] == "True"
    assert store.lookup(fp_a, ["r1"]).n_stored_rows == 3
    print("8. conflict keep-first (never silently overwrite): OK")

    # 9. persistence across instances + for_data_dir keying
    store2 = FeatureStore(root, "animals")
    assert store2.lookup(fp_a, ["r3"]).values["r3"] == "True"
    other = FeatureStore.for_data_dir("/tmp/other_ds")
    assert other.dataset == "other_ds" and not other._values_path(fp_a).exists()
    print("9. persistence across instances + per-dataset isolation: OK")

    # 10. row_keys_for and cast_value
    df = pd.DataFrame({"id": ["a", "b"], "col": ["x", "y"]})
    assert list(row_keys_for(df, ["id"], ["col"])) == ["a", "b"]
    keys = row_keys_for(df, [], ["col"])
    assert keys.iloc[0] != keys.iloc[1] and len(keys.iloc[0]) == 40
    assert cast_value("True", "bool") is True
    assert cast_value("0", "bool") is False
    assert cast_value("3", "int") == 3
    assert cast_value("0.5", "float") == 0.5
    print("10. row_keys_for (id join / hash fallback) + cast_value: OK")

    # 11. kill switch
    os.environ["LDB_FEATURE_STORE"] = "0"
    dead = FeatureStore.for_data_dir("/tmp/animals")
    assert not dead.enabled
    assert dead.resolve(spec_a, cfg, False, ["r1"]).source == "new"
    os.environ.pop("LDB_FEATURE_STORE")
    print("11. env kill switch disables reads/writes: OK")

    _shutil.rmtree(root)
    print("ALL FEATURE STORE SELF-TESTS PASSED")
