# pylint: disable=invalid-name,too-many-instance-attributes
# pylint: disable=missing-function-docstring,duplicate-code
"""Engine-facing LiteDBX workload facade."""

import copy
import logging
import os
from dataclasses import dataclass, field
from fractions import Fraction
from math import comb
from pathlib import Path
from time import time
from typing import Any

import numpy as np
import pandas as pd

from data_structure import LdbDataManager, SemCQ, SemUCQ
from data_structure.annotation_sampling import (
    AnnotationSelection,
    AnnotationStratumSample,
)
from llm import LdbLLMClient
from workloads.config_schema import validate_workload_config
from workloads.core.coreset_maintainer import CoresetMaintainer
from workloads.core.feature_pipeline import FeaturePipeline
from workloads.core.preprocessing import Preprocessing
from workloads.core.query_execution import QueryExecution
from workloads.core.reporting import Reporting
from workloads.core.ucq_exec import flatten_sem_queries

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiteDBXRuntimeSnapshot:
    """Captured LiteDBX runtime state for export and resumed evaluation.

    Holds the data/annotation state together with the trained components
    built on it, so downstream work (e.g. certificate estimation under a
    reduced label budget) can resume without rebuilding the feature space,
    coreset, or query machinery.
    """

    data_manager: LdbDataManager
    annotation_selections: dict[str, AnnotationSelection]
    feature_pipeline: FeaturePipeline
    coreset_maintainer: CoresetMaintainer
    query_execution: QueryExecution
    calibration: dict = field(default_factory=dict)


def experiment_checkpoint_path(
    exp_group: str,
    scenario: str,
    exp_patch: dict,
    dynamic_setting: list[float],
) -> Path:
    """Build an experiment checkpoint path from its complete identity."""
    path = Path(__file__).parent.parent / ".data_ckpt" / exp_group / scenario
    if exp_patch:
        exp_term = "_".join(
            f"{key}={value}" for key, value in exp_patch.items()
        )
        path /= exp_term
    return path / "_".join(str(step) for step in dynamic_setting)


class LdbWorkload:
    """LiteDBX workload API consumed by :class:`ldb_engine.LdbEngine`."""

    # What a branch deploys when rule distillation returns an empty UCQ
    # although its annotated coreset holds positives (user order
    # 2026-12-10; made default 2026-12-14): "forest_rules" (default)
    # exports the training forest itself as the UCQ (each positive leaf
    # of each tree is one conjunction); "" keeps the empty rule
    # (``WHERE FALSE``). Read when a QueryExecution is built.
    empty_rule_fallback: str = "forest_rules"

    def __init__(
        self,
        data_dir: str,
        scenario: str,
        queries: dict[str, SemUCQ],
        config: dict,
    ) -> None:
        self.llm_client = LdbLLMClient()

        self.data_dir = data_dir
        self.scenario = scenario
        # All-UCQ workload contract (plain filter queries arrive wrapped
        # in self-named single-branch UCQs): flatten to engine-level
        # branch SemCQs here; the engine and every downstream component
        # only ever see the flat dict, keyed by engine query name.
        flat_queries, ucq_map = flatten_sem_queries(queries)
        self.queries: dict[str, SemCQ] = flat_queries
        self.ucq_map: dict[str, list[str]] = ucq_map
        self.ucqs: dict[str, SemUCQ] = dict(queries)
        validate_workload_config(config)
        self.config = dict(config)
        self.enable_cache = True
        self._load_config_values()

        self.CKPT_path = (
            Path(__file__).parent.parent
            / ".data_ckpt"
            / self.scenario
            / "_".join(str(step) for step in self.dynamic_setting)
        )
        self._ensure_query_ckpts()

        self.usage_statistics = self._init_usage_statistics(
            self.dynamic_setting
        )

        self._init_components()

    def _init_components(self) -> None:
        self._preprocessing = Preprocessing(
            llm_client=self.llm_client,
            data_manager=self.data_manager,
            queries=self.queries,
            ckpt_path=self.CKPT_path,
            usage_statistics=self.usage_statistics,
            enable_cache=self.enable_cache,
        )
        (
            self._feature_pipeline,
            self._coreset_maintainer,
            self._query_execution,
        ) = self._build_runtime_components(
            self.data_manager, self.enable_cache)
        self._reporting = Reporting(self.usage_statistics)

    def _build_runtime_components(
        self, data_manager: LdbDataManager, enable_cache: bool
    ) -> tuple[FeaturePipeline, CoresetMaintainer, QueryExecution]:
        """Build feature/coreset/query components bound to a data manager.

        Used both for the live runtime (``self.data_manager``) and for the
        isolated probe snapshot, whose components must operate on the
        deep-copied data manager rather than the live one.
        """
        feature_pipeline = FeaturePipeline(
            data_manager=data_manager,
            queries=self.queries,
            ckpt_path=self.CKPT_path,
            llm_client=self.llm_client,
            usage_statistics=self.usage_statistics,
            b_lab=self.b_lab,
            b_se=self.b_se,
            b_fs=self.b_fs,
            enable_hitl=self.enable_hitl,
            enable_cache=enable_cache,
        )
        coreset_maintainer = CoresetMaintainer(
            data_manager=data_manager,
            config=self.config,
            enable_conf_pred=self.enable_conf_pred,
            enable_conf_struct=self.enable_conf_struct,
        )
        query_execution = QueryExecution(
            coreset_maintainer=coreset_maintainer,
            data_manager=data_manager,
            queries=self.queries,
            config=self.config,
            llm_client=self.llm_client,
            dynamic_setting=self.dynamic_setting,
            b_rew=self.b_rew,
            b_lab=self.b_lab,
            delta=self.delta,
            enable_subj=self.enable_subj,
            enable_obj=self.enable_obj,
            enable_cache=enable_cache,
            empty_rule_fallback=self.empty_rule_fallback,
        )
        return feature_pipeline, coreset_maintainer, query_execution

    @staticmethod
    def _init_usage_statistics(dynamic_setting: list[float]) -> list[dict]:
        return [
            {
                item: {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_cost": 0.0,
                    "completion_cost": 0.0,
                    "total_cost": 0.0,
                }
                for item in [
                    "sigma_augmentation",
                    "feature_space_init",
                    "feature_space_refine",
                    "feature_space_dedup",
                    "materialize_labeled_full",
                    "materialize_unlabeled_full",
                    "materialize_unlabeled_inc",
                ]
            }
            for _ in range(len(dynamic_setting))
        ]

    # ------------------------------------------------------------------
    # Public engine-facing API
    # ------------------------------------------------------------------

    async def run_partial_evaluation(
        self, debug: bool = False, *, certificate: bool = False
    ) -> tuple[
        dict,
        dict[str, Any],
        LiteDBXRuntimeSnapshot,
        dict[str, set[tuple]],
        dict[str, pd.DataFrame],
    ]:
        # float phase seconds + model-swap accounting (list intervals)
        durations: dict[str, Any] = {}
        # epoch bounds of each timed phase, for swap-interval exclusion
        # (user order 2026-11-18: engine-initiated model swaps are
        # servicing overhead, not query time)
        phase_bounds: dict[str, tuple[float, float]] = {}

        phase_start = time()
        self.data_manager.init_data_stream()
        self.data_manager.init_sigma_satisfied_data()
        if os.environ.get("LDB_DISABLE_PREFILTER") == "1":
            # R3.D13 variant run: skip the LLM prefilter UCQ stage and mirror
            # the zero-suggestion downstream state (no base features eligible)
            # so schema columns stay out of rewrite candidates — identical to
            # queries where the prefilter suggests nothing.
            for q_name in self.queries:
                self.data_manager.relevant_base_features[q_name] = []
        else:
            self._preprocessing.refine_sigma_satisfied_data()
        durations["preprocessing"] = time() - phase_start
        phase_bounds["preprocessing"] = (phase_start, time())

        phase_start = time()
        step_start = phase_start
        await self._feature_pipeline.construct_feature_space()
        attr_gen_end = time()
        durations["coreset_attr_gen"] = attr_gen_end - step_start
        phase_bounds["coreset_attr_gen"] = (step_start, attr_gen_end)
        annotation_start = attr_gen_end
        # Only the certified arm reserves ceil(0.3 * budget) for verification.
        # Its training set cannot be retried after looking at discarded labels.
        train_budget = self.b_lab * 7 // 10 if certificate else self.b_lab
        if certificate and train_budget < 1:
            raise ValueError(
                "Certification requires a training and a validation label"
            )
        annotation_selections = await self.data_manager.acquire_annotation(
            b_lab=train_budget,
            seed=self.random_seed,
            use_hitl=self.enable_hitl,
            enable_cache=self.enable_cache,
            retry_single_class=not certificate,
        )
        annotation_end = time()
        durations["coreset_annotation"] = annotation_end - annotation_start
        phase_bounds["coreset_annotation"] = (annotation_start, annotation_end)
        # Snapshot the pre-coreset probe state for certificate estimation.
        # The snapshot owns a deep copy of the data manager plus fresh
        # components bound to that copy, so certificate estimation runs in
        # full isolation and never mutates the live runtime state.
        probe_data_manager = copy.deepcopy(self.data_manager)
        (
            probe_feature_pipeline,
            probe_coreset_maintainer,
            probe_query_execution,
        ) = self._build_runtime_components(probe_data_manager, False)
        probe_query_execution.matrix_name_suffix = "_probe"
        probe_snapshot = LiteDBXRuntimeSnapshot(
            data_manager=probe_data_manager,
            annotation_selections=copy.deepcopy(annotation_selections),
            feature_pipeline=probe_feature_pipeline,
            coreset_maintainer=probe_coreset_maintainer,
            query_execution=probe_query_execution,
        )
        if certificate:
            verify_start = time()
            annotation_selections = await self._freeze_and_verify(
                probe_snapshot
            )
            durations["coreset_freeze_verify"] = time() - verify_start
            phase_bounds["coreset_freeze_verify"] = (
                verify_start,
                time(),
            )
        init_coreset_start = time()
        await self.data_manager.init_coreset(
            annotation_selections=annotation_selections,
            use_hitl=self.enable_hitl,
            enable_cache=self.enable_cache,
        )
        step_end = time()
        durations["coreset_init_coreset"] = step_end - init_coreset_start
        phase_bounds["coreset_init_coreset"] = (init_coreset_start, step_end)
        durations["coreset_feature_space"] = step_end - step_start
        phase_bounds["coreset_feature_space"] = (step_start, step_end)

        step_start = step_end
        await self._feature_pipeline.sync_coreset_features(tag="init")
        step_end = time()
        durations["coreset_sync"] = step_end - step_start
        phase_bounds["coreset_sync"] = (step_start, step_end)

        step_start = step_end
        # Cross-branch semantic dedup (user order 2026-12-02): after every
        # branch materialized its candidates, one LLM review merges
        # same-concept features onto canonical columns BEFORE trimming, so
        # the final materialization never pays for a duplicate.
        self.dedup_report = (
            await self._feature_pipeline.dedup_feature_space_across_branches()
        )
        step_end = time()
        durations["feature_dedup"] = step_end - step_start
        phase_bounds["feature_dedup"] = (step_start, step_end)

        step_start = step_end
        await self._feature_pipeline.rank_and_trim_feature_space()
        step_end = time()
        durations["query_trim"] = step_end - step_start
        phase_bounds["query_trim"] = (step_start, step_end)

        step_start = step_end
        if self.enable_coreset_expansion:
            self._coreset_maintainer.expand_coresets(inc_round=0)
        step_end = time()
        durations["coreset_expand"] = step_end - step_start
        durations["coreset_total"] = step_end - phase_start

        phase_start = time()
        step_start = phase_start
        (
            retrieved_results,
            retrieved_frames,
            execution_trace,
        ) = await self._query_execution.execute_queries(
            enable_rewrite=self.enable_rewrite,
            enable_enrich=self.enable_enrich,
            debug=debug,
        )
        step_end = time()
        durations["query_rewrite"] = step_end - step_start
        durations["query_total"] = step_end - phase_start
        phase_bounds["query_rewrite"] = (step_start, step_end)
        phase_bounds["query_total"] = (phase_start, step_end)

        # Swap-interval exclusion (user order 2026-11-18): gross stays
        # keyed as before; each phase overlapped by an engine-initiated
        # servem.sh swap additionally reports net + overlap, and the
        # swap intervals + probe overhead ride along for the run summary.
        swap_mgr = getattr(self.llm_client, "auto_swap", None)
        if swap_mgr is not None:
            if getattr(swap_mgr, "probe_seconds", 0.0):
                durations["ensure_probe_total_s"] = round(
                    swap_mgr.probe_seconds, 3)
            if swap_mgr.intervals:
                durations["model_swap_total_s"] = swap_mgr.total_seconds()
                durations["model_swap_intervals"] = list(swap_mgr.intervals)
                for phase, (t0, t1) in phase_bounds.items():
                    overlap = swap_mgr.overlap_seconds(t0, t1)
                    if overlap > 0:
                        durations[f"{phase}__swap_overlap_s"] = round(
                            overlap, 3)
                        durations[f"{phase}__net_s"] = round(
                            durations[phase] - overlap, 3)

        return (
            execution_trace,
            durations,
            probe_snapshot,
            retrieved_results,
            retrieved_frames,
        )

    def final_retrieved_tables(
        self,
        retrieved_tables: dict[str, pd.DataFrame],
        rerun: bool,
        incremental_results: list,
    ) -> dict[str, pd.DataFrame]:
        """Only the final, published snapshot can answer a dynamic run."""
        if rerun or len(incremental_results) != len(self.dynamic_setting) - 1:
            raise RuntimeError("Incremental evaluation did not finish")
        if not incremental_results:
            return retrieved_tables
        last_round = incremental_results[-1]["eval_results"]
        return {
            q_name: last_round[q_name]["trans_eval"]["retrieved_frame"]
            for q_name in self.queries
        }

    def _prefix_truth(self, step: int) -> dict[str, pd.DataFrame]:
        """Reconstruct gold branch rows for evaluation only (pre-aggregation)."""
        truth = {}
        for name in self.queries:
            parts = []
            for batch in self.data_manager.sigma_satisfied_data[: step + 1]:
                rec = batch[name]
                for frame, labels in (
                    (rec["ldb_data"].df, rec["labels"]),
                    (rec["selected_data"], rec["selected_labels"]),
                    (rec["discarded_data"], rec["discarded_labels"]),
                ):
                    if len(labels):
                        parts.append(frame.iloc[labels.to_numpy(dtype=bool)])
            truth[name] = (
                pd.concat(parts, ignore_index=True)
                if parts
                else rec["ldb_data"].df.head(0)
            )
        return truth

    def evaluate_ucqs(
        self, tables: dict[str, pd.DataFrame], *, step: int = -1
    ) -> dict[str, dict[str, Any]]:
        """Score prefixes locally and full answers against official GT."""
        if step == -1:
            step = len(self.dynamic_setting) - 1
        prefix = (
            self._prefix_truth(step) if self.dynamic_setting[step] < 1 else None
        )
        results: dict[str, dict[str, Any]] = {}
        for name, ucq in self.ucqs.items():
            missing = [b for b in ucq.queries if b not in tables]
            if missing:
                raise KeyError(
                    f"SemUCQ {name!r} needs branch tables {missing} that "
                    "were not exported."
                )
            answer = ucq.assembler({b: tables[b] for b in ucq.queries})
            if prefix is None:
                gold = ucq.gt_path
            elif len(ucq.queries) == 1:
                # Score against ALL positives of the prefix (full-set F1).
                gold = prefix[next(iter(ucq.queries))]
            else:
                gold = ucq.assembler({b: prefix[b] for b in ucq.queries})
            metrics = ucq.evaluator(answer, gold)
            logger.info(
                "SemUCQ '%s' answer evaluated: kind=%s quality=%s",
                name,
                metrics.get("kind"),
                metrics.get("quality", metrics.get("f1")),
            )
            results[name] = {"answer": answer, "metrics": metrics}
        return results

    @staticmethod
    def error_bound(B: float, pi: float) -> float:
        if B is None or pi is None:
            raise ValueError("Both B and pi must be non-negative numbers")
        if B < 0 or B > 1 or pi < 0 or pi > 1:
            raise ValueError("Both B and pi must be in the range [0, 1]")
        if 0 <= B < pi:
            return 2 * (pi - B) / (2 * pi - B)
        return 0.0

    def compute_error_bound(
        self, q_name: str, stream_idx: int, B: float
    ) -> float:
        """Compute the error bound for a given query and stream index."""
        if stream_idx != 0:
            raise ValueError("Use the return rate from the updated snapshot")
        return self.error_bound(B, self.certificate_details[q_name]["r"])

    async def _freeze_and_verify(
        self, probe_snapshot: LiteDBXRuntimeSnapshot
    ) -> dict[str, AnnotationSelection]:
        """Fit on T only, then sample V from the untouched remaining scope."""
        annotation_selections = probe_snapshot.annotation_selections
        await probe_snapshot.data_manager.init_coreset(
            annotation_selections=annotation_selections,
            use_hitl=self.enable_hitl,
            enable_cache=self.enable_cache,
        )
        await probe_snapshot.feature_pipeline.sync_coreset_features(tag="init")
        # The snapshot predates the main run's dedup, so the probe applies
        # the SAME dedup (fingerprint-cached review) before trimming —
        # otherwise the certificate would bound a different feature space
        # than the one the main run deploys.
        await probe_snapshot.feature_pipeline.dedup_feature_space_across_branches()
        await probe_snapshot.feature_pipeline.rank_and_trim_feature_space()
        if self.enable_coreset_expansion:
            probe_snapshot.coreset_maintainer.expand_coresets(inc_round=0)
        (
            probe_retrieved_data,
            probe_frames,
            _,
        ) = await probe_snapshot.query_execution.execute_queries(
            enable_rewrite=self.enable_rewrite,
            enable_enrich=self.enable_enrich,
            debug=False,
        )

        # Evaluate the *frozen* deployed answers (including known-label
        # bypasses). Re-extracting held-out features would change the rule.
        rng = np.random.default_rng([self.random_seed, 1])
        samples = {}
        for name, selection in annotation_selections.items():
            record = self.data_manager.sigma_satisfied_data[0][name]
            frame = record["ldb_data"].df
            train = selection.indices
            remaining = frame.index.difference(train)
            count = min(self.b_lab - len(train), len(remaining))
            check = pd.Index(rng.choice(remaining, count, replace=False))
            # Duplicate keys are allowed (the SemBench GTs carry them):
            # rows sharing a key share the prediction ``key in frozen``.
            keys = frame[self.queries[name].selected]
            frozen = probe_retrieved_data[name]

            sample = train.append(check)
            predictions = [
                key in frozen
                for key in keys.loc[sample].itertuples(index=False, name=None)
            ]
            mistakes = record["labels"].loc[sample].astype(bool) != predictions
            probe_snapshot.calibration[name] = {
                "frozen": frozen,
                "frame": probe_frames[name],
                "e_init": int(mistakes.loc[train].sum()),
                "x": int(mistakes.loc[check].sum()),
                "M": len(remaining),
                "h": count,
            }
            # Conditional on T, it is a census stratum. Each sampled row
            # in the complement represents |Omega - T| / |V| tuples.
            if count and selection.strata:
                samples[name] = AnnotationSelection(
                    train.append(check),
                    "stratified_random",
                    (
                        AnnotationStratumSample(len(train), train, train[:0]),
                        AnnotationStratumSample(
                            len(remaining), check[:0], check
                        ),
                    ),
                )
            else:
                samples[name] = AnnotationSelection(
                    train.append(check), "uniform"
                )
        return samples

    async def estimate_error_certificates(
        self,
        probe_snapshot: LiteDBXRuntimeSnapshot,
        final_retrieved_data: dict[str, set[tuple]],
        selection_ratio: float = 0.7,
    ) -> dict[str, float]:
        """Compare final answers with the frozen probe on the same keys."""
        if selection_ratio != 0.7 or not probe_snapshot.calibration:
            raise ValueError("Run a certified build with the 70/30 split first")
        self.certificate_details = {}
        for name, evidence in probe_snapshot.calibration.items():
            scope = probe_snapshot.data_manager.sigma_satisfied_data[0][name]
            size = scope["candidate_size"]
            final = final_retrieved_data[name]
            # Simultaneous over natural queries and all their branches.
            # A shared branch uses the most restrictive allocation.
            fanout = max(len(bs) for bs in self.ucq_map.values() if name in bs)
            alpha = Fraction(str(self.delta)) / (len(self.ucqs) * fanout)
            if getattr(self.data_manager, "finite_pool", None) is not None:
                # Reserve the other half for the two shift tails.
                alpha /= 2
            m, h = evidence["M"], evidence["h"]
            upper = self.remaining_error_limit(m, h, evidence["x"], alpha)
            if not self.queries[name].Ps:
                upper = 0  # exact structural pass-through
            u = (evidence["e_init"] + upper) / size if size else 0.0
            d = len(evidence["frozen"] ^ final) / size if size else 0.0
            r = len(final) / size if size else 0.0
            bound = min(1.0, u + d)
            self.certificate_details[name] = {
                "omega": size,
                "train": size - m,
                "h": h,
                "alpha": float(alpha),
                "e_init": evidence["e_init"],
                "x": evidence["x"],
                "k_plus": upper,
                "U": u,
                "d": d,
                "B": bound,
                "r": r,
                "psi": self.error_bound(bound, r),
            }
            logger.info(
                "Certificate %s: %s", name, self.certificate_details[name]
            )
        return {q: stats["B"] for q, stats in self.certificate_details.items()}

    @staticmethod
    def remaining_error_limit(m: int, h: int, x: int, alpha: float) -> int:
        """Largest k with P[Hypergeom(m, k, h) <= x] strictly above alpha."""
        if not 0 <= x <= h <= m or not 0 < alpha < 1:
            raise ValueError("Invalid finite-population certificate inputs")
        if h == 0:
            return m
        # Exact integer comparison matters at the strict CDF boundary.
        # Only h+1 terms at most, independent of the size of the dataset.
        threshold = Fraction(str(alpha)) * comb(m, h)
        lo, hi = 0, m
        while lo < hi:
            mid = (lo + hi + 1) // 2
            tail = sum(
                comb(mid, j) * comb(m - mid, h - j)
                for j in range(max(0, h - (m - mid)), min(x, mid) + 1)
            )
            if tail > threshold:
                lo = mid
            else:
                hi = mid - 1
        return lo

    async def run_incremental_evaluation(
        self, error_certificates: dict[str, float]
    ) -> tuple[bool, list[Any]]:
        if len(self.dynamic_setting) <= 1:
            logger.info(
                "No incremental evaluation setting found. Skipping inc_eval."
            )
            return False, []

        from functools import partial

        from workloads.core.dynamic_refresh import refresh_rewrites

        return await self._query_execution.incremental_processing(
            error_certificates=error_certificates,
            ucqs=self.ucqs,
            refresh=partial(refresh_rewrites, self),
        )

    def report_results(
        self, execution_trace: dict[str, Any], results: list[Any]
    ) -> None:
        self._reporting.report_evaluation_trace(execution_trace)
        if results:
            self._reporting.report_dynamic_results(results)
        self._reporting.report_usage_statistics()

    def build_result_payload(
        self,
        execution_trace: dict[str, Any],
        phase_durations: dict[str, Any],
        incremental_results: list[Any],
        retrieved_tables: dict[str, pd.DataFrame] | None = None,
        ucq_results: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "scenario": self.scenario,
            "queries": list(self.queries.keys()),
            "dynamic_setting": self.dynamic_setting,
            "execution_trace": execution_trace,
            "phase_durations": phase_durations,
            "incremental_results": incremental_results,
            "usage_statistics": self.usage_statistics[0],
        }
        if retrieved_tables is not None:
            payload["retrieved_tables"] = retrieved_tables
        if ucq_results is not None:
            payload["ucq_results"] = ucq_results
        return payload

    def inject_exp_setting(self, exp_group: str, exp_patch: dict) -> None:
        assert exp_group != "", (
            "Exp group cannot be empty when injecting exp setting."
        )
        assert exp_patch is not None, (
            "Exp patch cannot be None when injecting exp setting."
        )
        updated_config = {**self.config, **exp_patch}
        validate_workload_config(updated_config)
        self.config = updated_config
        for key, value in exp_patch.items():
            logger.info("Exp patch applied: %s=%s", key, value)

        self._load_config_values()

        self.CKPT_path = experiment_checkpoint_path(
            exp_group=exp_group,
            scenario=self.scenario,
            exp_patch=exp_patch,
            dynamic_setting=self.dynamic_setting,
        )
        self._ensure_query_ckpts()
        self.data_manager.set_ckpt_path(self.CKPT_path)
        self._init_components()

    def set_cache_enabled(self, enable_cache: bool) -> None:
        """Set the process cache policy before workload execution."""
        if self.enable_cache == enable_cache:
            return
        self.enable_cache = enable_cache
        logger.info(
            "Cache reads and writes are %s for this workload.",
            "enabled" if enable_cache else "disabled",
        )
        self._init_components()

    def _load_config_values(self) -> None:
        self.random_seed = self.config["random_seed"]
        self.b_lab = self.config["b_lab"]
        self.b_se = self.config["b_se"]
        self.b_rew = self.config["b_rew"]
        self.b_fs = self.config["b_fs"]
        self.delta = self.config["delta"]
        self.enable_hitl = self.config["enable_hitl"]
        self.enable_conf_pred = self.config["enable_conf_pred"]
        self.enable_conf_struct = self.config["enable_conf_struct"]
        self.enable_enrich = self.config["enable_enrich"]
        self.enable_rewrite = self.config["enable_rewrite"]
        self.enable_coreset_expansion = self.config["enable_coreset_expansion"]
        self.enable_subj = self.config.get("enable_subj", True)
        self.enable_obj = self.config.get("enable_obj", True)
        self.dynamic_setting = self.config["dynamic_setting"]
        self.data_manager = LdbDataManager(
            data_dir=self.data_dir,
            scenario=self.scenario,
            queries=self.queries,
            llm_client=self.llm_client,
            dynamic_steps=self.dynamic_setting,
        )

        if not (self.enable_subj or self.enable_obj):
            raise ValueError(
                "At least one of enable_subj or enable_obj must be True."
            )

    def _ensure_query_ckpts(self) -> None:
        for q_name in self.queries:
            (self.CKPT_path / q_name).mkdir(parents=True, exist_ok=True)

    def update_statistics(self, key: str, value: dict) -> None:
        assert key in self.usage_statistics[0], f"Invalid statistics key: {key}"
        for stat_key, stat_value in value.items():
            self.usage_statistics[0][key][stat_key] += stat_value

    def _update_statistics(self, key: str, value: dict) -> None:
        self.update_statistics(key, value)
