"""Categorical thresholds must keep their meaning on later streams."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from data_structure.data_stream import DataStream
from data_structure.ldb_data import LdbData
from data_structure.sigma_satisfied_data import SigmaSatisfiedData
from workloads.core.query_execution import QueryExecution
from workloads.utils import category_maps, encode_features


class EncodingTest(TestCase):
    def test_prescribed_prefixes_match_at_shared_checkpoints(self):
        dataset = LdbData(
            df=pd.DataFrame({"id": range(10)}),
            config=dict(id_features=["id"], base_features=[], foreign_keys=[]),
        )
        order = [9, 0, 1, 7, 4, 5, 6, 2, 3, 8]
        for grid in ([0.6, 0.8, 1], [0.6, 0.7, 0.8]):
            stream = DataStream()
            stream.init(dataset, grid, 42, order)
            self.assertEqual(stream[0].df.id.tolist(), order[:6])
            frames = [batch.df for batch in stream[: grid.index(0.8) + 1]]
            self.assertEqual(pd.concat(frames).id.tolist(), order[:8])
        with self.assertRaises(ValueError):
            DataStream().init(dataset, [1], 42, [0] * 10)

    def test_unseen_categories_do_not_renumber_known_values(self):
        train = pd.DataFrame({"city": ["B", "C"]})
        test = pd.DataFrame({"city": ["A", "C"], "id": [5, 7]}, index=[2, 3])
        codes = encode_features(test, category_maps(train))
        self.assertEqual(codes.city.tolist(), [-1, 1])
        self.assertEqual(test.city.tolist(), ["A", "C"])
        self.assertTrue(codes.id.equals(test.id))

    def test_deployed_rule_reuses_training_codes_on_single_category_batch(self):
        def data(start, values):
            frame = pd.DataFrame(
                {"id": range(start, start + len(values)), "status": values}
            )
            return LdbData(
                df=frame,
                config={
                    "id_features": ["id"],
                    "base_features": [],
                    "foreign_keys": [],
                },
            )

        train = data(0, ["Current", "Former"] * 8)
        scope = SigmaSatisfiedData()
        batches = [data(16, ["Current", "Former"] * 4), data(24, ["Former"])]
        for batch in batches:
            record = scope.new_record(batch)
            record.update(
                labels=batch.df.status == "Former", candidate_size=len(batch.df)
            )
            scope.append({"a": record})
        manager = SimpleNamespace(
            complete_dataset=train,
            sigma_satisfied_data=scope,
            eval_query_quality=scope.eval_query_quality,
            coresets={
                "a": dict(
                    ldb_data=train,
                    observed_size=16,
                    estimated_selectivity=0.5,
                    labels=train.df.status == "Former",
                )
            },
            relevant_base_features={},
            rewrite_rules={},
            per_query_trimmed_names={},
            enriched_features={"a": [SimpleNamespace(target_col="status")]},
            trimmed_feature_names=["status"],
            selection_mode={"mode": "single_k", "single_k": 1},
        )
        queries = {"a": SimpleNamespace(Ps=[True], selected=["id"])}
        executor = QueryExecution(
            None, manager, queries, {"loo_step": 16}, None, [0.8, 1], 5, 20, 0.2
        )
        with patch.object(executor, "_dump_selection_matrix"):
            best, _ = executor._rewrite_and_execute_query()
        self.assertEqual(best["trans_eval"]["a"]["f1"], 1.0)
        answers, _, _ = executor._evaluate_prefix("a", 1)
        self.assertIn((24,), answers["retrieved_data"])
