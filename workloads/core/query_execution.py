# pylint: disable=missing-function-docstring,too-many-locals
# pylint: disable=invalid-name,import-outside-toplevel,unused-argument
# pylint: disable=too-many-arguments,too-many-positional-arguments
# pylint: disable=too-many-instance-attributes,consider-using-enumerate
# pylint: disable=consider-using-generator,too-many-lines,too-many-statements
"""Query rewrite, execution, and incremental evaluation helpers."""

import json
import logging
import math
import os
from collections import Counter
from time import perf_counter, time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from data_structure import LdbData, LdbDataManager, SemCQ
from llm import LdbLLMClient
from workloads.core.coreset_maintainer import CoresetMaintainer
from workloads.core.dynamic import (
    Snapshot,
    branch_shift_budget,
    check_finite_pool,
    compute_inc_error_certificate,
    query_evidence,
    scope_quality,
    transfer_terms,
)
from workloads.core.rewrite_candidates import (
    EXPANDED_FOREST,
    ForestConfig,
    RewriteCandidate,
    build_forest_configs,
    build_rewrite_candidates,
    select_forest_config,
)
from workloads.core.semantic_features import predicate_key  # noqa: F401  (kept: shared identity helper, used by drivers)
from workloads.utils import (
    apply_rules,
    category_maps,
    clf_to_rules,
    encode_features,
    forest_to_rules,
    loss_by_selectivity,
    train_classifier,
)

logger = logging.getLogger(__name__)


class QueryExecution:
    """Methods for query rewrite/execution and incremental evaluation."""

    def __init__(
        self,
        coreset_maintainer: CoresetMaintainer,
        data_manager: LdbDataManager,
        queries: dict[str, SemCQ],
        config: dict[str, Any],
        llm_client: LdbLLMClient,
        dynamic_setting: list[float],
        b_rew: int,
        b_lab: int,
        delta: float,
        enable_subj: bool = True,
        enable_obj: bool = True,
        enable_cache: bool = True,
        empty_rule_fallback: str = "forest_rules",
    ) -> None:
        self._coreset_maintainer = coreset_maintainer
        self.data_manager = data_manager
        self.queries = queries
        # A selective refit narrows execution. Its penalties still use the
        # original workload, independently of which other branches failed.
        self.workload_size = len(queries)
        # An evolving workload re-applies every deployed rule to later
        # data prefixes, so the training category codes travel with the
        # rule. A static workload keeps the per-frame encoding.
        self.shared_encoding = len(dynamic_setting) > 1
        self.config = config
        self.llm_client = llm_client
        self.dynamic_setting = dynamic_setting
        self.b_rew = b_rew
        self.b_lab = b_lab
        self.delta = delta
        self.enable_subj = enable_subj
        self.enable_obj = enable_obj
        self.enable_cache = enable_cache
        if empty_rule_fallback not in ("", "forest_rules"):
            raise ValueError(
                "empty_rule_fallback must be '' or 'forest_rules', got "
                f"{empty_rule_fallback!r}."
            )
        self.empty_rule_fallback = empty_rule_fallback

    async def execute_queries(
        self,
        enable_rewrite: bool,
        enable_enrich: bool,
        debug: bool = False,
    ) -> tuple[dict[str, set[tuple]], dict[str, pd.DataFrame], dict]:
        if not enable_rewrite:
            await self._execute_without_rewrite(debug=debug)
            return {}, {}, {}
        if not enable_enrich:
            self._execute_without_enrichment(debug=debug)
            return {}, {}, {}
        best_result, execution_trace = self._rewrite_and_execute_query(
            debug=debug
        )
        retrieved_data = {
            q_name: best_result["trans_eval"][q_name]["retrieved_data"] \
                for q_name in self.queries
        }
        retrieved_frames = {
            q_name: best_result["trans_eval"][q_name]["retrieved_frame"] \
                for q_name in self.queries
        }

        return retrieved_data, retrieved_frames, execution_trace

    def _rewrite_and_execute_query(
        self, debug: bool = False
    ) -> tuple[dict, dict]:
        assert self.data_manager.trimmed_feature_names, (
            "No available features to be selected."
        )
        candidates = build_rewrite_candidates(
            feature_count=len(self.data_manager.trimmed_feature_names),
            minimum_feature_count=1,
            include_external_only=bool(
                self.data_manager.complete_dataset.base_features
            ),
        )
        execution_trace = {}
        rules_trace = {}
        # Prefix candidates differ in columns, but use the same training rows.
        encodings = {q: {} for q in self.queries}
        for index, candidate in enumerate(candidates):
            execution_results = self._init_execution_results()
            execution_results["candidate_eval_time"] = {}
            for q_name in self.queries:
                candidate_started_at = perf_counter()
                query_results = self._execute_rewrite_candidate(
                    q_name=q_name,
                    candidate=candidate,
                    rules_trace=rules_trace,
                    debug=debug,
                    encoding_cache=encodings[q_name],
                )
                candidate_elapsed_time = perf_counter() - candidate_started_at
                execution_results["candidate_eval_time"][q_name] = (
                    candidate_elapsed_time
                )
                logger.info(
                    "Rewrite candidate %s for query %s completed in %.6f "
                    "seconds.",
                    candidate,
                    q_name,
                    candidate_elapsed_time,
                )
                self._record_execution_results(
                    execution_results, q_name, query_results
                )
            execution_results["L_avg"] = sum(
                execution_results["L_static"].values()
            ) / len(self.queries)
            execution_trace[index] = execution_results

        best_query_metric = None
        if self.enable_subj and self.enable_obj:
            best_query_metric = "L_static"
        elif self.enable_subj and not self.enable_obj:
            best_query_metric = "L_subj"
        elif self.enable_obj and not self.enable_subj:
            best_query_metric = "L_obj"
        else:
            raise ValueError(
                "At least one of enable_subj or enable_obj must be True."
            )

        best_results = self._compose_best_per_query(
            execution_trace, candidates, best_query_metric)
        self._dump_selection_matrix(
            execution_trace, candidates, best_results, best_query_metric
        )
        execution_trace[len(execution_trace)] = best_results
        for q_name in self.queries:
            self.data_manager.rewrite_rules[q_name] = {
                "active_external_features": list(
                    best_results["features"][q_name]
                ),
                "candidate": best_results["candidate"][q_name],
                "ucq": list(best_results["rules"][q_name]),
                "category_maps": best_results["category_maps"][q_name],
            }
            logger.info(
                "Selected rewrite for query %s with features %s; "
                "L_static = %.4f",
                q_name,
                best_results["features"][q_name],
                best_results["L_static"][q_name],
            )
        return best_results, execution_trace

    def _pure_structural_passthrough_labels(
        self, q_name: str, stream_indices: range
    ) -> list[pd.Series]:
        """All-True predicted labels for a Ps=[] branch (user order
        2026-11-24): Sigma alone fully defines the branch's semantics,
        so every Sigma-satisfied row passes -- annotation, label
        propagation, and rewrite learning are meaningless (and the
        0-column feature matrix they would train on is the historical
        cars-Q6 face-branch crash). Empty streams keep the empty-series
        convention of the apply_rules paths.
        """
        labels = []
        for i in stream_indices:
            stream_record = self.data_manager.sigma_satisfied_data[i][q_name]
            df = stream_record["ldb_data"].df
            if df.empty:
                labels.append(pd.Series(dtype=int))
            else:
                labels.append(pd.Series(True, index=df.index))
        return labels

    def _pure_structural_candidate_result(
        self, q_name: str, candidate: RewriteCandidate
    ) -> dict[str, Any]:
        """Passthrough candidate result for a Ps=[] branch: the
        Sigma-satisfied rowset IS the branch answer (exact SQL
        semantics -- zero approximation loss, no annotation or
        propagation cost; all rewrite candidates are identical for
        such a branch, so L_static=0 loses nothing in selection)."""
        pred_Y = self._pure_structural_passthrough_labels(q_name, range(1))[0]
        self.data_manager.sigma_satisfied_data[0][q_name][
            "propagated_labels"
        ] = pred_Y
        eval_results = self.data_manager.eval_query_quality(
            q_name=q_name,
            selected_cols=self.queries[q_name].selected,
            stream_idx=0,
            pred_labels=[pred_Y],
        )
        stream_stat = (
            self.data_manager.sigma_satisfied_data.compute_stream_stat(q_name)
        )
        logger.info(
            "Pure-structural passthrough for query %s (Ps=[]): %s "
            "Sigma-satisfied rows returned unrewritten.",
            q_name,
            len(pred_Y),
        )
        return {
            "candidate": candidate.kind,
            "candidate_feature_count": candidate.feature_count,
            "category_maps": {},
            "rules": [],
            "features": [],
            "pred_eval": eval_results,
            "trans_eval": eval_results,
            "L_rew": 0.0,
            "penalty_rew": 0.0,
            "L_LOO": 0.0,
            "penalty_LOO": 0.0,
            "L_obj": 0.0,
            "L_subj": 0.0,
            "L_static": 0.0,
            "memory_cost": 0.0,
            "stream_selectivities": stream_stat["stream_selectivities"],
            "overall_selectivity": stream_stat["overall_selectivity"],
            "stream_sizes": stream_stat["stream_sizes"],
            "total_size": stream_stat["total_size"],
            "forest_export": False,
        }

    def _candidate_feature_set(
        self, execution_trace: dict, index: int, q_name: str
    ) -> set[str]:
        return set(execution_trace[index]["features"][q_name])

    def _selection_key(self, execution_trace, metric: str, q_name: str):
        """Per-query argmin key over feasible candidates.

        Primary term is always the selection metric. On exact score
        ties, prefer the candidate whose active attributes carry more
        cross-branch vote ballots — the same votes that rank the voting
        arm  — falling back to the deeper
        prefix. Missing ballots (e.g. replay against pre-change
        checkpoints) degrade to the plain (metric, -index) key once.
        """
        votes = self.data_manager.feature_votes
        if votes:
            def key(index: int) -> tuple:
                share = sum(
                    votes.get(name, 0)
                    for name in self._candidate_feature_set(
                        execution_trace, index, q_name
                    )
                )
                return (
                    execution_trace[index][metric][q_name],
                    -1 * share,
                    -1 * index,
                )
        else:
            logger.warning(
                "Query %s: feature_votes unavailable; tie-break "
                "degrades to (metric, -index).",
                q_name,
            )

            def key(index: int) -> tuple:
                return (
                    execution_trace[index][metric][q_name],
                    -1 * index,
                )
        return key

    def _caliber_a_indices(
        self,
        execution_trace: dict,
        candidates: list[RewriteCandidate],
        q_name: str,
    ) -> list[int]:
        """Caliber-A feasible candidates: the
        query's active features must stay within the first
        ``per_query_budget`` of its window into the pool ranking."""
        windows = self.data_manager.per_query_trimmed_names or {}
        window = windows.get(q_name)
        if window is None:
            return list(range(len(candidates)))
        cap = self.data_manager.selection_mode.get("per_query_budget")
        allowed = set(window) if cap is None else set(window[:cap])
        feasible = [
            index
            for index in range(len(candidates))
            if self._candidate_feature_set(
                execution_trace, index, q_name
            )
            <= allowed
        ]
        if self.queries[q_name].Ps:
            non_empty = [
                index
                for index in feasible
                if self._candidate_feature_set(
                    execution_trace, index, q_name
                )
            ]
            if non_empty:
                feasible = non_empty
            else:
                logger.warning(
                    "Query %s: every feasible candidate has empty "
                    "active features; keeping the raw window filter.",
                    q_name,
                )
        return feasible

    def _compose_best_per_query(
        self,
        execution_trace: dict,
        candidates: list[RewriteCandidate],
        metric: str = "L_static",
    ) -> dict:
        """Compose each query's deployed rewrite per the selection mode.

        - ``quality`` (default): caliber A — per-query argmin over the
          candidates whose active features fit inside the query's capped
          window into the shared pool ranking.
        - ``single_k``: every query deploys the SAME prefix of length k
          (voting arm: shared ranking, cutoff first ``k`` features).
        """
        composite = self._init_execution_results()
        mode = self.data_manager.selection_mode.get("mode", "quality")
        single_k = self.data_manager.selection_mode.get("single_k")
        if mode == "single_k" and single_k is not None:
            # Alias collapsing can shorten the ranking below b_se * n;
            # the deepest available prefix stands in for deeper cutoffs.
            single_k = min(
                single_k, len(self.data_manager.trimmed_feature_names)
            )
        for q_name in self.queries:
            if mode == "single_k" and single_k is not None:
                best_index = next(
                    index
                    for index, candidate in enumerate(candidates)
                    if candidate.kind == "expanded_forest"
                    and candidate.feature_count == single_k
                )
            else:
                feasible = self._caliber_a_indices(
                    execution_trace, candidates, q_name
                )
                if not feasible:
                    feasible = [len(candidates) - 1]
                best_index = min(
                    feasible,
                    key=self._selection_key(
                        execution_trace, metric, q_name
                    ),
                )
            best = execution_trace[best_index]
            self._record_execution_results(composite, q_name, best[q_name])
        composite["L_avg"] = sum(composite["L_static"].values()) / len(
            self.queries
        )
        return composite

    _MATRIX_METRICS = ("precision", "recall", "f1", "err", "tp", "fp", "fn")

    # The certificate probe re-runs rewrite selection on its own (split)
    # annotations; its matrix must not clobber the live run's record.
    matrix_name_suffix: str = ""

    def _dump_selection_matrix(
        self,
        execution_trace: dict,
        candidates: list[RewriteCandidate],
        best_results: dict,
        metric: str,
    ) -> None:
        """Persist the per-(prefix, query) evaluation matrix plus the
        caliber derivations (user order 2026-12-02, for the 12-03
        coauthor discussion on paper-vs-engine selection semantics).

        Raw cells stay primary; the derivations are conveniences:
        - caliber A: per-query window-capped argmin (deployed quality arm)
        - caliber B workload: one shared prefix length, workload-level
          argmin of the mean static loss (paper alg:SEQR form)
        - caliber B per-query: shared prefixes, per-query argmin (the
          pre-2026-12-02 engine behavior)
        """
        n_candidates = len(candidates)
        cells = []
        for index in range(n_candidates):
            candidate = candidates[index]
            record = execution_trace[index]
            per_query = {}
            for q_name in self.queries:
                trans_eval = record["trans_eval"].get(q_name, {})
                per_query[q_name] = {
                    metric_name: trans_eval.get(metric_name)
                    for metric_name in self._MATRIX_METRICS
                }
                per_query[q_name].update(
                    {
                        "L_static": record["L_static"].get(q_name),
                        "L_subj": record["L_subj"].get(q_name),
                        "L_obj": record["L_obj"].get(q_name),
                        "features": list(
                            record["features"].get(q_name, [])
                        ),
                    }
                )
            cells.append(
                {
                    "index": index,
                    "k": candidate.feature_count,
                    "kind": candidate.kind,
                    "L_avg": record.get("L_avg"),
                    "queries": per_query,
                }
            )

        expanded = [
            cell
            for cell in cells
            if cell["kind"] == "expanded_forest"
        ]
        workload_best = min(
            expanded,
            key=lambda cell: (cell["L_avg"], -1 * cell["k"]),
        )
        caliber_b_workload = {
            "k": workload_best["k"],
            "L_avg": workload_best["L_avg"],
            "f1": {
                q_name: workload_best["queries"][q_name]["f1"]
                for q_name in self.queries
            },
        }
        caliber_b_per_query = {}
        for q_name in self.queries:
            best = min(
                expanded,
                key=lambda cell: (
                    cell["queries"][q_name]["L_static"],
                    -1 * cell["k"],
                ),
            )
            caliber_b_per_query[q_name] = {
                "k": best["k"],
                "L_static": best["queries"][q_name]["L_static"],
                "f1": best["queries"][q_name]["f1"],
                "features": best["queries"][q_name]["features"],
            }
        caliber_a = {
            q_name: {
                "deployed_features": list(
                    best_results["features"][q_name]
                ),
                "L_static": best_results["L_static"][q_name],
                "f1": best_results["trans_eval"][q_name].get("f1"),
            }
            for q_name in self.queries
        }

        matrix = {
            "pool_order": list(self.data_manager.trimmed_feature_names),
            "windows": self.data_manager.per_query_trimmed_names,
            "voting_ranking": self.data_manager.voting_feature_names,
            "selection_mode": dict(self.data_manager.selection_mode),
            "cells": cells,
            "derivations": {
                "caliber_a_deployed": caliber_a,
                "caliber_b_workload": caliber_b_workload,
                "caliber_b_per_query": caliber_b_per_query,
            },
        }
        matrix_path = (
            self.data_manager.ckpt_path
            / f"selection_matrix{self.matrix_name_suffix}.json"
        )
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        with open(matrix_path, "w") as matrix_file:
            json.dump(matrix, matrix_file, indent=2, default=str)
        logger.info(
            "Selection matrix (%s candidates x %s queries) written to %s.",
            len(cells),
            len(self.queries),
            matrix_path,
        )

    def _init_execution_results(self) -> dict[str, Any]:
        stats = [
            "candidate",
            "candidate_feature_count",
            "category_maps",
            "rules",
            "features",
            "pred_eval",
            "trans_eval",
            "L_rew",
            "penalty_rew",
            "L_LOO",
            "penalty_LOO",
            "L_obj",
            "L_subj",
            "L_static",
            "memory_cost",
            "stream_selectivities",
            "overall_selectivity",
            "stream_sizes",
            "total_size",
            "forest_export",
        ]
        execution_results: dict[str, Any] = {stat: {} for stat in stats}
        execution_results["L_avg"] = float("inf")
        return execution_results

    def _execute_rewrite_candidate(
        self,
        q_name: str,
        candidate: RewriteCandidate,
        rules_trace: dict[str, list],
        debug: bool,
        encoding_cache: dict[str, dict[str, int]] | None = None,
    ) -> dict[str, Any]:
        if not self.queries[q_name].Ps:
            return self._pure_structural_candidate_result(q_name, candidate)
        active_external_features = self._active_external_features(
            q_name, candidate
        )

        coreset = self.data_manager.coresets[q_name]
        observed_size = coreset["observed_size"]
        all_train_X = self._select_candidate_features(
            ldb_data=coreset["ldb_data"],
            active_external_features=active_external_features,
            candidate_kind=candidate.kind,
            eligible_base_features=self.data_manager.relevant_base_features.get(
                q_name
            ),
        )
        all_train_Y = coreset["labels"].astype(int)
        test_X = self._select_candidate_features(
            ldb_data=self.data_manager.sigma_satisfied_data[0][q_name][
                "ldb_data"
            ],
            active_external_features=active_external_features,
            candidate_kind=candidate.kind,
            eligible_base_features=self.data_manager.relevant_base_features.get(
                q_name
            ),
        )

        maps: dict[str, dict[str, int]] = {}
        if self.shared_encoding:
            maps = category_maps(all_train_X, encoding_cache)
            all_train_X = encode_features(all_train_X, maps)
            test_X = encode_features(test_X, maps)

        observed_X = all_train_X.iloc[:observed_size]
        observed_Y = all_train_Y.iloc[:observed_size]
        estimated_selectivity = coreset["estimated_selectivity"]
        if estimated_selectivity is None:
            estimated_selectivity = float(observed_Y.mean())
        forest_configs = build_forest_configs()
        forest_errors = [
            compute_subjective_error(
                X=observed_X,
                Y=observed_Y,
                forest_config=config,
                query_size=self.workload_size,
                data_size=observed_size,
                delta=self.delta,
                loo_step=self.config["loo_step"],
            )
            for config in forest_configs
        ]
        evaluated_labels = max(
            1, math.ceil(observed_size / self.config["loo_step"])
        )
        forest_config = select_forest_config(
            configs=forest_configs,
            estimated_losses=[
                error + penalty for error, penalty in forest_errors
            ],
            loss_resolution=1.0 / evaluated_labels,
        )
        forest_index = forest_configs.index(forest_config)
        L_LOO, penalty_LOO = forest_errors[forest_index]

        train_X = all_train_X
        train_Y = all_train_Y

        memory_cost = (
            self.memory_cost(train_X)
            + self.memory_cost(test_X)
            + self.memory_cost(train_Y)
        )
        rules_trace.setdefault(q_name, [])
        pred_Y_li, rules, forest_export = self._propagate_and_extract_rules(
            train_X=train_X,
            train_Y=train_Y,
            sample_weight=None,
            test_X=test_X,
            forest_config=forest_config,
            rule_evidence_size=observed_size,
            allowed_rule_features=set(all_train_X.columns),
            debug=debug,
        )
        rules_trace[q_name].append(rules)
        self.data_manager.sigma_satisfied_data[0][q_name][
            "propagated_labels"
        ] = pred_Y_li[0]

        trans_Y = apply_rules(rules, encode_features(test_X))
        if forest_export:
            logger.info(
                "Empty distilled rule for query %s with %s (%s): exported "
                "the training forest as %d conjunction(s) (%d of %d Sigma "
                "rows selected).",
                q_name,
                candidate,
                active_external_features,
                len(rules),
                int(trans_Y.sum()),
                len(trans_Y),
            )
        pred_eval_results = self.data_manager.eval_query_quality(
            q_name=q_name,
            selected_cols=self.queries[q_name].selected,
            stream_idx=0,
            pred_labels=pred_Y_li,
        )
        trans_eval_results = self.data_manager.eval_query_quality(
            q_name=q_name,
            selected_cols=self.queries[q_name].selected,
            stream_idx=0,
            pred_labels=[trans_Y],
        )

        rule_feature_count = len(
            {predicate[0] for conjunction in rules for predicate in conjunction}
        )
        L_rew, penalty_rew = compute_objective_error(
            pred_Y=pred_Y_li[0],
            trans_Y=trans_Y,
            b_rew=self.b_rew,
            schema_arity=max(1, rule_feature_count),
            query_size=self.workload_size,
            selected_data_size=len(pred_Y_li[0]) + observed_size,
            delta=self.delta,
            selectivity=estimated_selectivity,
        )
        penalty_rew *= 0.01
        L_obj = L_rew + penalty_rew

        penalty_LOO *= 0.01
        L_subj = L_LOO + penalty_LOO
        L_static = L_obj + L_subj

        if debug:
            logger.info(
                "Estimated %s for %s: L_obj=%.4f, L_subj=%.4f",
                candidate.kind,
                q_name,
                L_obj,
                L_subj,
            )
        stream_stat = (
            self.data_manager.sigma_satisfied_data.compute_stream_stat(q_name)
        )
        return {
            "candidate": candidate.kind,
            "candidate_feature_count": candidate.feature_count,
            "category_maps": maps,
            "rules": rules,
            "features": active_external_features,
            "pred_eval": pred_eval_results,
            "trans_eval": trans_eval_results,
            "L_rew": L_rew,
            "penalty_rew": penalty_rew,
            "L_LOO": L_LOO,
            "penalty_LOO": penalty_LOO,
            "L_obj": L_obj,
            "L_subj": L_subj,
            "L_static": L_static,
            "memory_cost": memory_cost,
            "stream_selectivities": stream_stat["stream_selectivities"],
            "overall_selectivity": stream_stat["overall_selectivity"],
            "stream_sizes": stream_stat["stream_sizes"],
            "total_size": stream_stat["total_size"],
            "forest_export": forest_export,
        }

    def _forest_export_due(
        self, train_X: pd.DataFrame, train_Y: pd.Series
    ) -> bool:
        """Empty-rule fallback condition (user order 2026-12-10).

        clf_to_rules fits a surrogate tree to the forest's predictions on
        the unlabeled Sigma frame, so an empty rule says that no positive
        region survived distillation -- not that the trees hold no positive
        leaf. With ``empty_rule_fallback="forest_rules"`` a branch whose
        distillation returned no UCQ although its annotated coreset holds
        positives (and it has at least one active feature) exports the
        training forest itself as its UCQ; when its trees hold no positive
        leaf, the same forest refitted with single-row leaves is exported
        instead. Enabled by default (pass ``empty_rule_fallback=""`` to
        keep empty distilled rules as ``WHERE FALSE``).
        """
        return (
            self.empty_rule_fallback == "forest_rules"
            and train_X.shape[1] > 0
            and bool((train_Y > 0).any())
        )

    def _active_external_features(
        self, q_name: str, candidate: RewriteCandidate
    ) -> list[str]:
        """Resolve materialized features used by one candidate.

        Window entries that sit outside the trimmed pool ride along at
        every prefix: a floor-fallback label (feature_selection
        empty-window floor) is in the branch's window but not in the
        pool, where it ranks at importance zero (one-class coreset) and
        survives the ``b_se * n`` cut only by draw order. Filtering
        actives by pool membership alone made that floor rescue dead
        code on the unlucky draws (medical Q7__txt s106: the label was
        materialized from the store onto all 1180 remaining rows, yet
        resolved to zero active features and the rewrite collapsed to a
        base-feature rule firing on the 20-row coreset). Normal-path
        windows are pool subsets by construction, so this union only
        ever adds the branch's own floor label -- constant across
        prefixes, already materialized, no extraction cost.
        """
        enriched = self.data_manager.enriched_features[q_name]
        feature_count = candidate.feature_count or 0
        allowed = set(self.data_manager.trimmed_feature_names[:feature_count])
        window = self.data_manager.per_query_trimmed_names or {}
        allowed.update(
            name
            for name in window.get(q_name, [])
            if name not in self.data_manager.trimmed_feature_names
        )
        return [
            spec.target_col for spec in enriched if spec.target_col in allowed
        ]

    @staticmethod
    def _select_candidate_features(
        ldb_data: LdbData,
        active_external_features: list[str],
        candidate_kind: str,
        eligible_base_features: list[str] | None = None,
    ) -> pd.DataFrame:
        """Select the exact columns fitted by one rewrite candidate."""
        selected = ldb_data.select_active_features(active_external_features)
        if candidate_kind == "external_forest":
            return selected.loc[:, sorted(active_external_features)]
        if eligible_base_features is None:
            return selected
        eligible = set(eligible_base_features) | set(active_external_features)
        return selected.loc[
            :, [column for column in selected.columns if column in eligible]
        ]

    def _propagate_and_extract_rules(
        self,
        train_X: pd.DataFrame,
        train_Y: pd.Series,
        sample_weight: np.ndarray | None,
        test_X: pd.DataFrame,
        forest_config: ForestConfig = EXPANDED_FOREST,
        rule_evidence_size: int | None = None,
        allowed_rule_features: set[str] | None = None,
        debug: bool = False,
    ) -> tuple[list[pd.Series], list, bool]:
        """Label propagation plus the branch's UCQ. The third value says
        whether an empty distillation fell back to the forest export."""
        if train_X.shape[1] == 0:
            return [pd.Series(1, index=test_X.index, dtype=int)], [], False

        clf, pred_Y_li = perform_label_propagation(
            train_X,
            train_Y,
            [test_X],
            sample_weight=sample_weight,
            forest_config=forest_config,
        )
        encoded_train_X = encode_features(train_X)
        evidence_size = (
            len(train_X) if rule_evidence_size is None else rule_evidence_size
        )
        if not 0 < evidence_size <= len(train_X):
            raise ValueError(
                "Rule evidence size must be within the training data."
            )
        rules = clf_to_rules(
            clf,
            feature_names=train_X.columns.tolist(),
            disjunction_budget=self.b_rew,
            X_train=encoded_train_X.iloc[:evidence_size].to_numpy(),
            y_train=train_Y.iloc[:evidence_size].to_numpy(),
            X_reference=encode_features(test_X).to_numpy(),
            y_reference=pred_Y_li[0].to_numpy(),
            sample_weight=None,
            allowed_rule_features=allowed_rule_features,
            debug=debug,
        )
        forest_export = not rules and self._forest_export_due(train_X, train_Y)
        if forest_export:
            def export(forest: RandomForestClassifier) -> list:
                return forest_to_rules(
                    forest,
                    feature_names=train_X.columns.tolist(),
                    disjunction_budget=self.b_rew,
                    X_train=encoded_train_X.to_numpy(),
                    y_train=train_Y.to_numpy(),
                    sample_weight=sample_weight,
                    allowed_rule_features=allowed_rule_features,
                    debug=debug,
                )

            rules = export(clf)
            if not rules and forest_config.min_samples_leaf > 1:
                # No positive leaf: the forest needs min_samples_leaf rows per
                # leaf, so a positive that is the only row its features mark
                # cannot be split off and every tree stops at a root leaf
                # voting negative.  Refit the same forest with single-row
                # leaves (same depth, same tree count) and export that one.
                logger.info(
                    "Training forest has no positive leaf; exporting the "
                    "forest refitted with min_samples_leaf=1."
                )
                rules = export(
                    train_classifier(
                        encode_features(train_X),
                        train_Y,
                        n_estimators=forest_config.n_estimators,
                        max_depth=forest_config.max_depth,
                        min_samples_leaf=1,
                        sample_weight=sample_weight,
                    )
                )
        return pred_Y_li, rules, forest_export

    @staticmethod
    def _record_execution_results(
        execution_results: dict[str, Any],
        q_name: str,
        query_results: dict[str, Any],
    ) -> None:
        execution_results[q_name] = query_results
        for key, value in query_results.items():
            execution_results[key][q_name] = value

    def _execute_without_enrichment(self, debug: bool = False) -> None:
        for q_name in self.queries:
            if not self.queries[q_name].Ps:
                trans_Y = self._pure_structural_passthrough_labels(
                    q_name, range(1)
                )[0]
                self.data_manager.sigma_satisfied_data[0][q_name][
                    "propagated_labels"
                ] = trans_Y
                trans_eval_results = self.data_manager.eval_query_quality(
                    q_name=q_name,
                    selected_cols=self.queries[q_name].selected,
                    stream_idx=0,
                    pred_labels=[trans_Y],
                )
                print("=" * 30)
                print(trans_eval_results)
                print("=" * 30)
                continue
            active_external_features = []
            train_X = self.data_manager.coresets[q_name][
                "ldb_data"
            ].select_active_features(active_external_features)
            train_Y = self.data_manager.coresets[q_name]["labels"].astype(int)
            sample_weight = None
            test_X = self.data_manager.sigma_satisfied_data[0][q_name][
                "ldb_data"
            ].select_active_features(active_external_features)
            memory_cost = (
                self.memory_cost(train_X)
                + self.memory_cost(test_X)
                + self.memory_cost(train_Y)
            )
            pred_Y_li, rules, _ = self._propagate_and_extract_rules(
                train_X=train_X,
                train_Y=train_Y,
                sample_weight=sample_weight,
                test_X=test_X,
                debug=debug,
            )
            self.data_manager.sigma_satisfied_data[0][q_name][
                "propagated_labels"
            ] = pred_Y_li[0]

            trans_Y = apply_rules(rules, encode_features(test_X))
            trans_eval_results = self.data_manager.eval_query_quality(
                q_name=q_name,
                selected_cols=self.queries[q_name].selected,
                stream_idx=0,
                pred_labels=[trans_Y],
            )

            print("=" * 30)
            print(trans_eval_results)
            print(f"Memory cost for query {q_name}: {memory_cost}")
            print("=" * 30)

    async def _execute_without_rewrite(self, debug: bool = False) -> None:
        from data_structure.llm_resp_templates import BooleanFeatureResponse

        assert len(self.data_manager.trimmed_feature_names) > 0, (
            "No available features to be selected."
        )

        for q_name in self.queries:
            if not self.queries[q_name].Ps:
                # Pure-structural branch: no conditions to ask the LLM
                # about; every Sigma row passes by semantics.
                pred_Y = self._pure_structural_passthrough_labels(
                    q_name, range(1)
                )[0]
                pred_eval_results = self.data_manager.eval_query_quality(
                    q_name=q_name,
                    selected_cols=self.queries[q_name].selected,
                    stream_idx=0,
                    pred_labels=[pred_Y],
                )
                print("=" * 30)
                print(pred_eval_results)
                print("=" * 30)
                continue
            # Same window-rides-along rule as _active_external_features:
            # floor-fallback labels sit in the window but outside the
            # trimmed pool and must stay resolvable here too.
            window = self.data_manager.per_query_trimmed_names or {}
            active_external_features = [
                spec.target_col
                for spec in self.data_manager.enriched_features[q_name]
                if spec.target_col in self.data_manager.trimmed_feature_names
                or (
                    spec.target_col in window.get(q_name, [])
                    and spec.target_col
                    not in self.data_manager.trimmed_feature_names
                )
            ]
            test_X = self.data_manager.sigma_satisfied_data[0][q_name][
                "ldb_data"
            ].select_active_features(active_external_features)

            sem_query = self.queries[q_name]
            prompt = (
                "Determine if the provided data item satisfies the following "
                "conditions: "
                + " AND ".join([pred.succ_cond for pred in sem_query.Ps])
            )

            data_items = [
                [", ".join([f"{col}: {val}" for col, val in row.items()])]
                for _, row in test_X.iterrows()
            ]

            resp = await self.llm_client.invoke_parallel(
                is_remote=False,
                modality="Text",
                prompt=prompt,
                data_items=data_items,
                response_model=BooleanFeatureResponse,
            )
            pred_Y = pd.Series([r.value for r in resp])

            pred_eval_results = self.data_manager.eval_query_quality(
                q_name=q_name,
                selected_cols=sem_query.selected,
                stream_idx=0,
                pred_labels=[pred_Y],
            )
            print("=" * 30)
            print(pred_eval_results)
            print("=" * 30)

    async def incremental_processing(
        self,
        error_certificates: dict[str, float],
        debug: bool = False,
        *,
        ucqs=None,
        refresh=None,
    ) -> tuple[bool, list]:
        """Check all queries, then refresh. External E9 drivers can attach
        dynamic.FinitePool to the pre-certified manager before this call.
        """
        if len(self.dynamic_setting) <= 1:
            return False, []
        eta = self.config.get("eta", 0.6)
        force = os.environ.get("LDB_FORCE_REUSE", "0") == "1"
        groups = (
            {name: list(q.queries) for name, q in ucqs.items()}
            if ucqs
            else {b: [b] for b in self.queries}
        )
        missing = [
            b
            for b, q in self.queries.items()
            if q.Ps and b not in error_certificates
        ]
        if missing:
            raise ValueError(
                f"Missing initial error certificates for {missing}"
            )

        manager = self.data_manager
        pool, reason = check_finite_pool(self, error_certificates, groups)
        anchors = {}
        rounds = []
        for step, ratio in enumerate(self.dynamic_setting):
            started = time()
            population_usage = Counter()
            results = {}
            changed = set()
            for b, query in self.queries.items():
                record = manager.sigma_satisfied_data[step][b]
                if step and record["candidate_size"]:
                    changed.add(b)
                    if query.Ps:
                        population_usage.update(
                            await manager.sync_sigma_satisfied_data_features(
                                q_name=b,
                                tag="init",
                                stream_idx=step,
                                enable_cache=self.enable_cache,
                            )
                        )
                        if self.config.get("enable_coreset_expansion", True):
                            self._coreset_maintainer.expand_query_coreset(
                                q_name=b, inc_round=step
                            )
                frozen, outputs, pred_eval = self._evaluate_prefix(
                    b, step, propagate=step > 0 and b in changed
                )
                if step == 0:
                    anchors[b] = Snapshot(
                        0,
                        frozen["omega"],
                        error_certificates[b] if query.Ps else 0.0,
                        outputs,
                    )
                terms = transfer_terms(anchors[b], step, pool.get(b), reason)
                evidence = compute_inc_error_certificate(
                    anchors[b],
                    outputs,
                    frozen["omega"],
                    len(frozen["retrieved_data"]),
                    u=terms["u"],
                )
                evidence.update(terms)
                if not query.Ps:
                    # An exact Sigma-only branch needs no labels or refresh.
                    evidence.update(
                        transfer="exact_structural",
                        u=0.0,
                        data_err=0.0,
                        error_certificate=0.0,
                        B_new=0.0,
                    )
                bound = evidence["B_new"]
                psi = compute_error_bound(bound, evidence["r"])
                if evidence["retained_flips"]:
                    changed.add(b)
                results[b] = {
                    **evidence,
                    "reoptimization_threshold": eta,
                    "pre_refresh_eval": frozen,
                    "pred_eval": pred_eval,
                    "trans_eval": frozen,
                    "post_B": bound,
                    "psi": psi,
                    "slack": bound - frozen["scope_error"],
                    "refreshed": False,
                }
                logger.info(
                    "Dynamic certificate for query '%s' in stream-%s: "
                    "B_new=%.4f, Err_new=%.4f, slack=%.4f, Psi_new=%.4f, "
                    "r_new=%.4f, |Omega|=%s, F1_reuse=%.4f.",
                    b,
                    step,
                    bound,
                    frozen["scope_error"],
                    bound - frozen["scope_error"],
                    psi,
                    evidence["r"],
                    frozen["omega"],
                    frozen["scope_f1"],
                )

            pre = query_evidence(manager, ucqs, step, results)
            if step == 0:
                initial = pre
                continue
            failed = [
                name
                for name, branches in groups.items()
                if changed.intersection(branches) and (pre[name]["B"] - initial[name]["B"]) > eta
            ]
            # Refit every learned input of a failed query exactly once.
            # All consumers of a shared input get a fresh assembled result.
            targets = {
                b
                for name in failed
                for b in groups[name]
                if self.queries[b].Ps and results[b]["omega"]
            }
            rebuilt = {}
            if targets and not force:
                if refresh is None:
                    raise RuntimeError("Selective refresh requires a workload")
                rebuilt = await refresh(step, targets)
                if rebuilt.keys() != targets:
                    raise RuntimeError("Incomplete selective refresh")
                if pool and any(
                    not 0
                    < cert.get("alpha", 0)
                    <= branch_shift_budget(self.delta, groups, b)
                    for b, cert in rebuilt.items()
                ):
                    # A custom refit may spend the whole static budget. Drop
                    # shift terms for the mixed post-state and later steps.
                    pool, reason = {}, "refresh_budget_mismatch"
                    for b, res in results.items():
                        if (
                            b not in rebuilt
                            and res["transfer"] == "finite_pool"
                        ):
                            res["post_u"] = 1.0
                            res["post_transfer"] = reason
                            res["post_B"] = min(
                                1.0,
                                (
                                    res["anchor_omega"] * res["anchor_B"]
                                    + res["retained_flips"]
                                    + res["added"]
                                )
                                / res["omega"],
                            )
                for b, certificate in rebuilt.items():
                    final, outputs, _ = self._evaluate_prefix(b, step)
                    # Built-in refits certify the merged scope. Replaying the
                    # published rule stream by stream must give the same keys.
                    verify = certificate.get("refresh_level") == "rewrite"
                    expected = certificate.pop("certified_keys", None)
                    if (verify or expected is not None) and (
                        expected != final["retrieved_data"]
                    ):
                        got = final["retrieved_data"]
                        _exp = set(expected or ())
                        raise RuntimeError(
                            f"Published rewrite for {b} differs from its "
                            "certificate"
                            f" [diag: certified={len(_exp)} retrieved={len(got)} "
                            f"only_certified={len(_exp - got)} only_retrieved={len(got - _exp)} "
                            f"sample_only_certified={sorted(_exp - got)[:3]} "
                            f"sample_only_retrieved={sorted(got - _exp)[:3]} "
                            f"refresh_level={certificate.get('refresh_level')} "
                            f"champion_gate={certificate.get('champion_gate')} "
                            f"rule_ucq={str(manager.rewrite_rules[b].get('ucq'))[:160]!r}]"
                        )
                    anchors[b] = Snapshot(
                        step, final["omega"], certificate["B"], outputs
                    )
                    results[b].update(
                        trans_eval=final,
                        refreshed=True,
                        recertification=certificate,
                        post_B=certificate["B"],
                    )
            post = (
                query_evidence(manager, ucqs, step, results, post=True)
                if rebuilt
                else pre
            )
            refreshed = [
                name
                for name, branches in groups.items()
                if rebuilt.keys() & set(branches)
            ]
            rounds.append(
                {
                    "inc_round": step,
                    "inc_ratio": ratio,
                    "eval_time": time() - started,
                    "population_usage": dict(population_usage),
                    "eval_results": results,
                    "eta": eta,
                    "force_reuse": force,
                    "failed_queries": failed,
                    "affected_queries": [
                        name
                        for name, branches in groups.items()
                        if changed.intersection(branches)
                    ],
                    "refreshed_queries": refreshed,
                    "refresh_level": "rewrite" if rebuilt else "none",
                    "post_refresh_above_eta": [
                        name for name in refreshed if post[name]["B"] > eta
                    ],
                    "pre_refresh": pre,
                    "post_refresh": post,
                    "initial": initial,
                }
            )
        return False, rounds

    def _evaluate_prefix(self, b, step, *, propagate=False):
        """Apply the frozen rewrite. Propagation is for maintenance only."""
        manager = self.data_manager
        query = self.queries[b]
        records = [
            batch[b] for batch in manager.sigma_satisfied_data[: step + 1]
        ]

        def evaluate(labels):
            return manager.eval_query_quality(
                q_name=b,
                selected_cols=query.selected,
                stream_idx=step,
                pred_labels=labels,
            )

        propagated = None
        if not query.Ps:
            labels = self._pure_structural_passthrough_labels(
                b, range(step + 1)
            )
        else:
            rule = manager.rewrite_rules[b]

            def select(data):
                features = self._select_candidate_features(
                    data,
                    rule["active_external_features"],
                    rule["candidate"],
                    manager.relevant_base_features.get(b),
                )
                return encode_features(features, rule.get("category_maps"))

            frames = [
                select(record["ldb_data"])
                if len(record["ldb_data"].df)
                else pd.DataFrame()
                for record in records
            ]
            labels = [
                apply_rules(rule["ucq"], frame)
                if len(frame)
                else pd.Series(dtype=int)
                for frame in frames
            ]
            if propagate:
                coreset = manager.coresets[b]
                train = select(coreset["ldb_data"])
                if not train.empty:
                    _, propagated = perform_label_propagation(
                        train, coreset["labels"].astype(int), frames
                    )
                    for rec, values in zip(records, propagated, strict=True):
                        rec["propagated_labels"] = values
        frozen = evaluate(labels)
        frozen.update(scope_quality(records, frozen, query.selected))
        return (
            frozen,
            tuple(v.to_numpy(dtype=bool, copy=True) for v in labels),
            evaluate(propagated) if propagated is not None else frozen,
        )

    def memory_cost(self, obj: pd.DataFrame | pd.Series) -> float:
        usage = obj.memory_usage(deep=True)
        if isinstance(usage, pd.Series):
            return float(usage.sum())
        return float(usage)


def compute_objective_error(
    pred_Y: pd.Series,
    trans_Y: pd.Series,
    b_rew: int,
    schema_arity: int,
    query_size: int,
    selected_data_size: int,
    delta: float,
    selectivity: float,
) -> tuple[float, float]:
    """Compute rewriting loss and penalty.

    Args:
        pred_Y: Predicted labels
        trans_Y: Translated labels
        schema_arity: Number of distinct features referenced by the rules
        query_size: Number of queries
        selected_data_size: Size of selected data
        delta: Delta parameter for penalty calculation
        selectivity: Query selectivity estimated from the annotation design

    Returns:
        Tuple of (L_rew, penalty)
    """
    pi = max(1e-6, min(1 - 1e-6, selectivity))

    # Compute rewriting loss
    L_rew = loss_by_selectivity(pred_Y, trans_Y, pi)

    # Compute the penalty
    Gamma_rew = max(pi, 1 - pi) / min(pi, 1 - pi)
    d_VC = b_rew * schema_arity * math.log(b_rew)

    penalty = Gamma_rew * math.sqrt(
        (d_VC * math.log(selected_data_size) + math.log(2 * query_size / delta))
        / selected_data_size
    )

    logger.info(
        "penalty: %.4f, Gamma_rew: %.4f, d_VC: %s, "
        "selected_data_size: %s, query_size: %s, delta: %s",
        penalty,
        Gamma_rew,
        d_VC,
        selected_data_size,
        query_size,
        delta,
    )
    logger.info(
        "pi: %.4f, sum(pred_Y): %s, len(pred_Y): %s",
        pi,
        sum(pred_Y),
        len(pred_Y),
    )

    return L_rew, penalty


def compute_subjective_error(
    X: pd.DataFrame,
    Y: pd.Series,
    query_size: int,
    data_size: int,
    delta: float,
    loo_step: int = 10,
    forest_config: ForestConfig = EXPANDED_FOREST,
) -> tuple[float, float]:
    """Compute LOO error and penalty for subjective error estimation.

    Args:
        X: Feature DataFrame
        Y: Labels
        schema_arity: Number of features in schema
        query_size: Number of queries
        data_size: Size of data
        delta: Delta parameter
        loo_step: Step size for LOO
        sample_weight: Optional training weights aligned with X and Y

    Returns:
        Tuple of (L_LOO, penalty)
    """

    # LOO error could only compute with at least 2 sample.
    if len(X) < 2:
        logger.warning(
            "Not enough data for LOO error computation. "
            "Returning L_LOO=0.0 and penalty=0.0."
        )
        return 0.0, 0.0

    # If no features are available, there is nothing to train on.
    # Treat this as the trivial baseline instead of fitting sklearn on a
    # zero-column matrix.
    if X.shape[1] == 0:
        logger.warning(
            "No features available for LOO error computation. "
            "Returning L_LOO=0.0 and penalty=0.0."
        )
        return 0.0, 0.0

    Y_loo = []
    Y_true = []

    X_encoded = encode_features(X)
    for i in range(0, len(X_encoded), loo_step):
        X_train = X_encoded.drop(index=i)
        Y_train = Y.drop(index=i)
        X_test = X_encoded.iloc[[i]]

        clf = train_classifier(
            X_train,
            Y_train,
            n_estimators=forest_config.n_estimators,
            max_depth=forest_config.max_depth,
            min_samples_leaf=forest_config.min_samples_leaf,
            sample_weight=None,
        )

        pred = clf.predict(X_test)[0]
        Y_loo.append(pred)
        Y_true.append(Y.iloc[i])

    Y_true_series = pd.Series(Y_true)
    Y_loo_series = pd.Series(Y_loo)

    # Compute LOO loss score
    pi = sum(Y) / len(Y)
    pi = max(
        1e-6, min(1 - 1e-6, pi)
    )  # Ensure pi is in (0, 1) to avoid extreme penalties
    L_LOO = loss_by_selectivity(Y_true_series, Y_loo_series, pi)

    # Compute the penalty
    Gamma_LOO = max(pi, 1 - pi) / min(pi, 1 - pi)

    penalty = Gamma_LOO * math.sqrt(
        math.log(2 * query_size / delta) / (2 * data_size)
    )

    return L_LOO, penalty


# ============================================================================
# Label Propagation Utilities
# ============================================================================


def perform_label_propagation(
    train_X: pd.DataFrame,
    train_Y: pd.Series,
    test_X_li: list[pd.DataFrame],
    sample_weight: np.ndarray | None = None,
    forest_config: ForestConfig = EXPANDED_FOREST,
    debug: bool = False,
) -> tuple[RandomForestClassifier, list[pd.Series]]:

    # Train the classifier on the training data.
    train_X_proc = encode_features(train_X)
    clf = train_classifier(
        train_X_proc,
        train_Y,
        n_estimators=forest_config.n_estimators,
        max_depth=forest_config.max_depth,
        min_samples_leaf=forest_config.min_samples_leaf,
        sample_weight=sample_weight,
    )

    pred_Y_li = []
    for i in range(len(test_X_li)):
        if test_X_li[i].empty:
            pred_Y_li.append(pd.Series(dtype=int))
            continue
        test_X_proc = encode_features(test_X_li[i])
        pred_Y_li.append(
            pd.Series(clf.predict(test_X_proc), index=test_X_li[i].index)
        )

    return clf, pred_Y_li


def compute_error_bound(B: float, pi: float) -> float:
    if B is None or pi is None:
        raise ValueError("Both B and pi must be non-negative numbers")
    if B < 0 or B > 1 or pi < 0 or pi > 1:
        raise ValueError("Both B and pi must be in the range [0, 1]")
    if 0 <= B < pi:
        return 2 * (pi - B) / (2 * pi - B)
    return 0.0
