"""Offline dynamic maintenance on tiny, pre-materialized partitions."""

import os
from dataclasses import replace
from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd
import yaml

from data_structure import (
    LdbData,
    LdbDataManager,
    SemCQ,
    SemPredicate,
    SemUCQ,
    SigmaSatisfiedData,
)
from data_structure.sem_query import Predicate
from ldb_engine import LdbEngine
from workloads.config_schema import validate_workload_config
from workloads.core.answer_eval import eval_filter
from workloads.core.dynamic import (
    FinitePool,
    Snapshot,
    check_finite_pool,
    compute_inc_error_certificate,
    initial_query_evidence,
    static_calibration,
)
from workloads.core.feature_pipeline import FeaturePipeline
from workloads.core.query_execution import QueryExecution
from workloads.core.ucq_exec import single, union_frames
from workloads.ldb_workload import LdbWorkload


class DynamicTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.config = yaml.safe_load(
            (Path(__file__).parents[1] / "workloads/config.yaml").read_text()
        )
        self.config.update(
            dynamic_setting=[0.6, 0.8, 1.0],
            eta=0,
            b_lab=6,
            k_neighbors=2,
            loo_step=10,
        )
        self.enterContext(patch.dict(os.environ, LDB_FORCE_REUSE="0"))
        self.enterContext(patch("builtins.print"))

    def workload(self):
        root = self.root
        frame = pd.DataFrame({"id": range(30), "feature": [0, 1] * 15})
        frame.to_csv(root / "data_full.csv", index=False)
        (root / "config.yaml").write_text(
            "id_features: [id]\nbase_features: []\nforeign_keys: []\n"
        )
        (root / "ground_truth").mkdir()
        gt = root / "ground_truth/a.csv"
        frame.loc[frame.feature == 1, ["id"]].to_csv(gt, index=False)
        predicate = SemPredicate("sound", "Audio", "positive", "positive?")
        branch = SemCQ(["id"], [], [predicate])
        query = SemUCQ(
            {"a": branch}, gt, single("a"), lambda a, p: eval_filter(a, p, "id")
        )
        for method in ("_default_ckpt_path", "_default_annotation_ckpt_path"):
            self.enterContext(
                patch.object(LdbDataManager, method, return_value=root)
            )
        self.enterContext(patch.object(LdbWorkload, "_ensure_query_ckpts"))
        self.enterContext(
            patch(
                "workloads.ldb_workload.LdbLLMClient",
                return_value=Mock(
                    auto_swap=None,
                    invoke=Mock(side_effect=AssertionError),
                    invoke_parallel=AsyncMock(side_effect=AssertionError),
                ),
            )
        )
        workload = LdbWorkload(
            str(root), "synthetic", {"Q": query}, self.config
        )
        workload.CKPT_path = root
        workload.set_cache_enabled(False)
        workload._preprocessing.refine_sigma_satisfied_data = Mock()
        for method in (
            "construct_feature_space",
            "sync_coreset_features",
            "dedup_feature_space_across_branches",
            "rank_and_trim_feature_space",
        ):
            self.enterContext(
                patch.object(FeaturePipeline, method, AsyncMock())
            )
        manager = workload.data_manager
        manager.sync_sigma_satisfied_data_features = AsyncMock(return_value={})
        manager.enriched_features = {
            "a": [SimpleNamespace(target_col="feature")]
        }
        manager.trimmed_feature_names = ["feature"]
        return workload

    async def test_real_engine_refreshes_and_advances_certificate(self):
        workload = self.workload()
        # Both draws take rows 6 and 7. The first releases the old V, which
        # then comes first in the residual and is redrawn on the next step.
        with patch("workloads.core.dynamic_refresh.np", wraps=np) as numpy:
            rng = Mock()
            rng.choice.return_value = np.array([2, 3])
            numpy.random.default_rng = Mock(return_value=rng)
            payload = await LdbEngine(workload).execute()
        first, last = payload["incremental_results"]
        for step, n in ((first, 24), (last, 30)):
            result = step["eval_results"]["a"]
            self.assertEqual(step["refreshed_queries"], ["Q"])
            self.assertEqual(step["refresh_level"], "rewrite")
            self.assertEqual(step["post_refresh_above_eta"], ["Q"])
            self.assertEqual(result["omega"], n)
            certificate = result["recertification"]
            self.assertNotIn("certified_keys", certificate)
            self.assertEqual(certificate["train"], 4)
            self.assertEqual(certificate["h"], 2)
            self.assertEqual(certificate["omega"], n)
            self.assertEqual(result["post_B"], step["post_refresh"]["Q"]["B"])
            self.assertEqual(
                certificate["r"],
                len(result["trans_eval"]["retrieved_data"]) / n,
            )
        first_a = first["eval_results"]["a"]
        last_a = last["eval_results"]["a"]
        self.assertEqual(
            first_a["anchor_B"], payload["error_certificates"]["a"]
        )
        self.assertEqual(last_a["anchor_B"], first_a["post_B"])
        self.assertEqual(last_a["anchor_omega"], 24)
        self.assertEqual(last_a["data_err"], 0.2)
        self.assertEqual(first_a["recertification"]["new_labels"], 2)
        self.assertEqual(last_a["recertification"]["new_labels"], 0)
        known = workload.data_manager.coresets["a"]["known_keys"]
        self.assertEqual(len(known), 8)
        self.assertIs(
            payload["retrieved_tables"]["a"],
            last_a["trans_eval"]["retrieved_frame"],
        )
        self.assertEqual(
            workload.data_manager.coresets["a"]["observed_size"], 6
        )

    async def test_text_refresh_preserves_prefilter_misses_in_each_stream(self):
        workload = self.workload()
        manager = workload.data_manager

        def refine():
            for batch in manager.sigma_satisfied_data:
                frame = batch["a"]["ldb_data"].df
                frame["keep"] = 1
                frame.loc[frame.index[frame.feature == 1][0], "keep"] = 0
            manager.refine_sigma_satisfied_data(
                "a", [[Predicate("keep", "==", 1)]]
            )
            for i, batch in enumerate(manager.sigma_satisfied_data):
                frame = batch["a"]["ldb_data"].df
                frame["feature"] = (
                    "Z" if i else frame.feature.map({0: "A", 1: "Z"})
                )

        workload._preprocessing.refine_sigma_satisfied_data.side_effect = refine
        result = await LdbEngine(workload).execute()
        maps = manager.rewrite_rules["a"]["category_maps"]
        self.assertEqual(maps["feature"], {"A": 0, "Z": 1})
        for batch in manager.sigma_satisfied_data:
            record = batch["a"]
            self.assertEqual(record["prefilter_discards"], 1)
            self.assertTrue(record["discarded_labels"].iloc[0])
        for i, event in enumerate(result["incremental_results"], 2):
            data = event["eval_results"]["a"]["trans_eval"]
            scope = event["post_refresh"]["Q"]
            self.assertEqual(event["refreshed_queries"], ["Q"])
            self.assertAlmostEqual(
                data["Err"] - scope["Err"], i / data["omega"]
            )
            self.assertEqual(scope["f1"], data["scope_f1"])
            self.assertEqual(scope["answer_f1"], data["f1"])

    async def test_shift_reserves_half_delta_even_on_recertification(self):
        workload = self.workload()
        workload.data_manager.finite_pool = object()  # unverified split
        result = await LdbEngine(workload).execute()
        self.assertEqual(
            result["certificate_details"]["a"]["alpha"], workload.delta / 2
        )
        for step in result["incremental_results"]:
            branch = step["eval_results"]["a"]
            self.assertEqual(branch["u"], 1.0)
            self.assertEqual(
                branch["recertification"]["alpha"], workload.delta / 2
            )

    async def test_force_reuse_five_points(self):
        self.config["dynamic_setting"] = [0.6, 0.7, 0.8, 0.9, 1.0]
        workload = self.workload()
        with patch.dict(os.environ, LDB_FORCE_REUSE="1"):
            payload = await LdbEngine(workload).execute()
        steps = payload["incremental_results"]
        self.assertEqual(len(steps), 4)
        self.assertEqual(steps[0]["initial"]["Q"]["omega"], 18)
        for step in steps:
            self.assertEqual(step["refreshed_queries"], [])
            self.assertEqual(step["failed_queries"], ["Q"])
            self.assertEqual(step["eval_results"]["a"]["anchor_round"], 0)
        self.assertEqual(steps[-1]["eval_results"]["a"]["data_err"], 0.4)

    async def test_partial_answer_uses_only_arrivals(self):
        self.config.update(dynamic_setting=[0.6, 0.8], eta=1)
        workload = self.workload()
        result = await LdbEngine(workload).execute()
        (step,) = result["incremental_results"]
        metrics = result["ucq_results"]["Q"]["metrics"]
        self.assertLess(metrics["n_gt"], 15)
        self.assertEqual(metrics["f1"], step["post_refresh"]["Q"]["answer_f1"])
        self.assertEqual(metrics["f1"], step["post_refresh"]["Q"]["f1"])
        self.assertEqual(
            step["initial"]["Q"]["B"], result["query_certificates"]["Q"]["B"]
        )

    async def test_static_uses_frozen_auxiliary_and_exact_tail(self):
        self.config.update(dynamic_setting=[1.0], b_lab=10)
        workload = self.workload()
        result = await LdbEngine(workload).execute(certificate=True)
        stats = result["certificate_details"]["a"]
        self.assertEqual((stats["train"], stats["h"]), (7, 3))
        self.assertEqual(stats["B"], min(1.0, stats["U"] + stats["d"]))
        self.assertEqual(stats["r"], len(result["retrieved_tables"]["a"]) / 30)
        # M=5, h=1, x=0. At four errors P(X=0)=0.2, excluded by >.
        self.assertEqual(workload.remaining_error_limit(5, 1, 0, 0.2), 3)
        self.assertEqual(workload.remaining_error_limit(5, 5, 2, 0.2), 2)

    def test_flip_count_and_return_rate(self):
        old = np.zeros(58, dtype=bool)
        new = old.copy()
        new[1] = True
        snapshot = Snapshot(0, 60, 0.25, (old,))
        result = compute_inc_error_certificate(
            snapshot, (new, np.zeros(20), np.zeros(20)), 100, 3
        )
        self.assertEqual(result["B_new"], 0.56)
        self.assertEqual(result["retained_flips"], 1)
        self.assertEqual(result["data_err"], 0.4)
        self.assertEqual(result["r"], 0.03)

    def test_threshold_config(self):
        for eta in [True, "1", -0.1, float("nan"), 1.1]:
            with self.assertRaises(ValueError):
                validate_workload_config({**self.config, "eta": eta})
        self.config.pop("eta")
        validate_workload_config(self.config)

    def branches(self, sizes=(3, 1, 0)):
        schema = {
            "id_features": ["id"],
            "base_features": ["city"],
            "foreign_keys": [],
        }
        queries = {
            b: SemCQ(["id"], [], [SemPredicate("x", "Audio", "x", "x?")])
            for b in ("a", "b", "other")
        }
        sigma = SigmaSatisfiedData()
        offset = 0
        for n in sizes:
            records = {}
            for b in queries:
                frame = pd.DataFrame(
                    {
                        "id": range(offset, offset + n),
                        "city": ["Z"] * n,
                    }
                )
                record = SigmaSatisfiedData.new_record(
                    LdbData(df=frame, config=schema)
                )
                record.update(
                    labels=pd.Series([True] * n, dtype=bool), candidate_size=n
                )
                records[b] = record
            sigma.append(records)
            offset += n
        manager = SimpleNamespace(
            sigma_satisfied_data=sigma,
            eval_query_quality=sigma.eval_query_quality,
            relevant_base_features={},
            sync_sigma_satisfied_data_features=AsyncMock(return_value={}),
            coresets={
                b: {
                    "ldb_data": LdbData(
                        df=pd.DataFrame(columns=["id", "city"]), config=schema
                    ),
                    "observed_size": 0,
                }
                for b in queries
            },
            rewrite_rules={
                b: {
                    "active_external_features": [],
                    "candidate": "expanded_forest",
                    "category_maps": {"city": {"A": 0, "Z": 1}},
                    "ucq": [[("city", 0.5, ">")]],
                }
                for b in queries
            },
        )
        ucqs = {
            "A": SemUCQ({"a": queries["a"]}, "unused", single("a"), Mock()),
            "AB": SemUCQ(
                {"a": queries["a"], "b": queries["b"]},
                "unused",
                lambda frames: union_frames(list(frames.values()), ["id"]),
                Mock(),
            ),
            "C": SemUCQ(
                {"other": queries["other"]}, "unused", single("other"), Mock()
            ),
        }
        execution = QueryExecution(
            None,
            manager,
            queries,
            {"eta": 0.25, "enable_coreset_expansion": False},
            None,
            [0.6, 0.8, 1],
            5,
            20,
            0.2,
        )
        return execution, ucqs

    def test_prefilter_cannot_remove_all_training_candidates(self):
        execution, _ = self.branches()
        records = execution.data_manager.sigma_satisfied_data
        records.refine(
            "a", [[Predicate("id", ">", 2)]], execution.queries, {}, "unused"
        )
        self.assertEqual(
            [step["a"]["candidate_size"] for step in records], [3, 1, 0]
        )

    def test_static_disagreement_after_union(self):
        execution, ucqs = self.branches()
        manager = execution.data_manager
        final = {b: execution._evaluate_prefix(b, 0)[0] for b in ("a", "b")}
        ucqs = {"AB": ucqs["AB"]}
        details = {b: dict(omega=3, U=0.1) for b in final}
        tables = {b: info["retrieved_frame"] for b, info in final.items()}
        # The probe missed all of a, but b already returned the same keys.
        aux = {"a": {"frame": tables["a"].head(0)}, "b": {"frame": tables["b"]}}
        work = SimpleNamespace(
            ucqs=ucqs,
            certificate_details=details,
            error_bound=LdbWorkload.error_bound,
        )
        evidence = initial_query_evidence(
            manager, ucqs, final, {"a": 1, "b": 0.1}
        )
        static_calibration(evidence, work, aux, tables)
        info = evidence["AB"]
        self.assertEqual(info["d"], 0)
        self.assertAlmostEqual(info["U"], 0.2)
        self.assertAlmostEqual(info["B"], 0.2)
        self.assertEqual(info["slack"], info["f1"] - info["psi"])

    async def test_composed_gate_shared_branch_and_empty_batch(self):
        execution, ucqs = self.branches()
        manager = execution.data_manager
        bounds = {"a": 0, "b": 0.1, "other": 0}
        initial = {b: execution._evaluate_prefix(b, 0)[0] for b in bounds}
        static = initial_query_evidence(manager, ucqs, initial, bounds)

        async def refit(step, targets):
            self.assertEqual(step, 1)
            self.assertEqual(targets, {"a", "b"})
            manager.rewrite_rules["a"]["ucq"] = []
            return {b: {"B": 0.3} for b in targets}

        rerun, (step, drained) = await execution.incremental_processing(
            bounds, ucqs=ucqs, refresh=refit
        )
        self.assertFalse(rerun)
        self.assertEqual(static, step["initial"])
        self.assertEqual(step["pre_refresh"]["A"]["B"], 0.25)
        self.assertEqual(step["pre_refresh"]["A"]["r"], 1.0)
        self.assertAlmostEqual(step["pre_refresh"]["AB"]["B"], 1.3 / 4)
        self.assertEqual(step["failed_queries"], ["AB"])
        self.assertEqual(step["refreshed_queries"], ["A", "AB"])
        self.assertEqual(step["post_refresh"]["A"]["r"], 0)
        self.assertEqual(step["post_refresh"]["AB"]["r"], 1)
        self.assertEqual(drained["pre_refresh"], step["post_refresh"])
        self.assertEqual(drained["failed_queries"], [])
        self.assertEqual(drained["eval_results"]["other"]["anchor_round"], 0)
        self.assertEqual(drained["eval_results"]["a"]["anchor_round"], 1)

    async def test_reject_missing_certs_and_stale_output(self):
        execution, _ = self.branches()
        with self.assertRaisesRegex(ValueError, "Missing initial"):
            await execution.incremental_processing({})
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            self.workload().final_retrieved_tables({}, True, [])

    async def test_projected_union_certifies_shared_branch_inputs_once(self):
        execution, ucqs = self.branches()
        manager = execution.data_manager
        manager.sync_sigma_satisfied_data_features.return_value = {
            "total_tokens": 5,
            "total_cost": 0.25,
        }
        ucqs["AB"].assembler = lambda frames: union_frames(
            list(frames.values()), ["id"]
        )[["city"]].drop_duplicates()

        async def refit(step, targets):
            manager.rewrite_rules["a"]["ucq"] = []
            return {b: {"B": 0.2} for b in targets}

        refresh = AsyncMock(side_effect=refit)
        _, (step, drained) = await execution.incremental_processing(
            {"a": 0, "b": 0.2, "other": 0}, ucqs=ucqs, refresh=refresh
        )
        refresh.assert_awaited_once_with(1, {"a", "b"})
        self.assertEqual(step["failed_queries"], ["AB"])
        self.assertEqual(step["refreshed_queries"], ["A", "AB"])
        self.assertEqual(
            step["population_usage"], {"total_tokens": 15, "total_cost": 0.75}
        )
        self.assertEqual(drained["population_usage"], {})
        self.assertAlmostEqual(step["pre_refresh"]["AB"]["B"], 2.6 / 8)
        evidence = step["post_refresh"]["AB"]
        self.assertEqual(evidence["scope"], "pre_aggregation")
        self.assertEqual(evidence["omega"], 8)
        self.assertEqual(evidence["B"], 0.2)
        self.assertEqual(evidence["Err"], 0.5)
        self.assertEqual(evidence["r"], 0.5)
        self.assertAlmostEqual(evidence["f1"], 2 / 3)

    def test_static_aggregate_weights_each_input_before_clipping(self):
        execution, ucqs = self.branches()
        manager = execution.data_manager
        b = manager.sigma_satisfied_data[0]["b"]
        b["ldb_data"].df = b["ldb_data"].df.head(2)
        b["labels"] = b["labels"].head(2)
        b["candidate_size"] = 2
        ucqs = {"AB": ucqs["AB"]}
        ucqs["AB"].assembler = lambda frames: pd.DataFrame(
            {"count": [len(frames["a"]) + len(frames["b"])]}
        )
        final = {b: execution._evaluate_prefix(b, 0)[0] for b in ("a", "b")}
        work = SimpleNamespace(
            ucqs=ucqs,
            certificate_details={
                "a": dict(omega=3, U=0.1, d=1 / 3),
                "b": dict(omega=2, U=0.85, d=0.5),
            },
            error_bound=LdbWorkload.error_bound,
        )
        evidence = initial_query_evidence(
            manager, ucqs, final, {"a": 0.1 + 1 / 3, "b": 1}
        )
        static_calibration(evidence, work, {}, {})
        info = evidence["AB"]
        self.assertEqual(info["omega"], 5)
        self.assertAlmostEqual(info["U"], 0.4)
        self.assertAlmostEqual(info["d"], 0.4)
        self.assertAlmostEqual(info["B"], 0.8)

    async def test_reject_refresh_with_different_published_keys(self):
        execution, ucqs = self.branches()

        async def refit(step, targets):
            stale = {(0,), (1,), (2,), (99,)}
            return {b: {"B": 0.1, "certified_keys": stale} for b in targets}

        with self.assertRaisesRegex(
            RuntimeError, "differs from its certificate"
        ):
            await execution.incremental_processing(
                {"a": 0, "b": 0.2, "other": 0}, ucqs=ucqs, refresh=refit
            )

    async def test_equal_threshold_and_independent_jump(self):
        execution, _ = self.branches((3, 1))
        execution.dynamic_setting = [0.6, 0.8]
        _, (step,) = await execution.incremental_processing(
            dict.fromkeys(execution.queries, 0.0)
        )
        self.assertEqual(step["failed_queries"], [])
        self.assertEqual(step["pre_refresh"]["a"]["B"], step["eta"])
        self.assertEqual(step["eval_results"]["a"]["anchor_round"], 0)

    def external_build(self):
        execution, ucqs = self.branches((120, 40, 40))
        manager = execution.data_manager
        for record in manager.sigma_satisfied_data[-1].values():
            record["ldb_data"].df["city"] = "A"
        manager.data_stream = [
            batch["a"]["ldb_data"] for batch in manager.sigma_satisfied_data
        ]
        for rule in manager.rewrite_rules.values():
            rule["external_snapshot_id"] = "paired"
        bounds = dict.fromkeys(execution.queries, 0.01)
        manager.finite_pool = FinitePool(
            snapshot_id="paired",
            record_id="id",
            group_column="city",
            batches=tuple(frozenset(d.df.id) for d in manager.data_stream),
            reference_ids=frozenset(range(20, 120)),
            build_ids=frozenset(range(20)),
            certificates={
                b: {
                    "B": bound,
                    "omega": 120,
                    "alpha": 0.01,
                    "scope_ids": frozenset(range(120)),
                    "snapshot_id": "paired",
                }
                for b, bound in bounds.items()
            },
            uniform_within_group=True,
        )
        return execution, ucqs, bounds

    async def test_finite_pool_uses_cumulative_group_counts_and_budget(self):
        execution, ucqs, bounds = self.external_build()
        with patch.dict(os.environ, LDB_FORCE_REUSE="1"):
            _, (first, last) = await execution.incremental_processing(
                bounds, ucqs=ucqs
            )
        a = first["eval_results"]["a"]
        epsilon = sqrt(log(120) / 80) + sqrt(log(120) / 200)
        self.assertEqual(a["transfer"], "finite_pool")
        self.assertAlmostEqual(a["epsilon"], epsilon)
        self.assertAlmostEqual(a["u"], 0.012 + epsilon)
        self.assertAlmostEqual(a["B_new"], (1.2 + 40 * a["u"]) / 160)
        self.assertAlmostEqual(
            first["pre_refresh"]["AB"]["B"], (2.4 + 80 * a["u"]) / 160
        )
        a = last["eval_results"]["a"]
        self.assertEqual(a["reference_counts"], {"Z": 100})
        self.assertEqual(a["arrival_counts"], {"Z": 40, "A": 40})
        self.assertAlmostEqual(a["S"], 0.5)
        self.assertAlmostEqual(
            a["u"], 0.512 + sqrt(log(120) / 160) + sqrt(log(120) / 200)
        )

    async def test_no_finite_pool_without_exclusion_or_budget(self):
        execution, ucqs, bounds = self.external_build()
        manager = execution.data_manager
        pool = manager.finite_pool
        groups = {name: list(q.queries) for name, q in ucqs.items()}
        for bad in (
            replace(pool, uniform_within_group=False),
            replace(pool, reference_ids=frozenset({0})),
            replace(pool, build_ids=frozenset({120})),
            replace(pool, batches=pool.batches[::-1]),
            replace(pool, snapshot_id="other"),
            replace(pool, group_column="id"),
            replace(
                pool,
                certificates={
                    **pool.certificates,
                    "a": {**pool.certificates["a"], "alpha": 0.02},
                },
            ),
        ):
            manager.finite_pool = bad
            self.assertEqual(
                check_finite_pool(execution, bounds, groups)[0], {}
            )
        manager.finite_pool = pool
        del manager.rewrite_rules["a"]["external_snapshot_id"]
        with patch.dict(os.environ, LDB_FORCE_REUSE="1"):
            _, (step, _) = await execution.incremental_processing(
                bounds, ucqs=ucqs
            )
        result = step["eval_results"]["a"]
        self.assertEqual(result["u"], 1.0)
        self.assertEqual(result["transfer"], "unverified_snapshot")

    async def test_refresh_invalidates_finite_pool(self):
        execution, ucqs, bounds = self.external_build()
        execution.config["eta"] = 0

        async def refit(step, targets):
            return {b: {"B": 0.01, "alpha": 0.01} for b in targets}

        _, (first, last) = await execution.incremental_processing(
            bounds, ucqs=ucqs, refresh=refit
        )
        self.assertEqual(first["eval_results"]["a"]["transfer"], "finite_pool")
        a = last["eval_results"]["a"]
        self.assertEqual(a["transfer"], "refresh_requires_new_reference")
        self.assertEqual(a["u"], 1)
        self.assertEqual(a["added"], 40)

    async def test_mixed_refresh_without_reserved_budget_is_conservative(self):
        execution, ucqs, bounds = self.external_build()
        execution.config["eta"] = 0.18

        async def refit(step, targets):
            return {b: {"B": 0.01} for b in targets}

        _, (first, last) = await execution.incremental_processing(
            bounds, ucqs=ucqs, refresh=refit
        )
        self.assertEqual(first["failed_queries"], ["AB"])
        self.assertLess(first["pre_refresh"]["C"]["B"], 0.18)
        self.assertAlmostEqual(first["post_refresh"]["C"]["B"], 41.2 / 160)
        self.assertEqual(
            last["eval_results"]["other"]["transfer"], "refresh_budget_mismatch"
        )
