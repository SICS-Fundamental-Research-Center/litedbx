"""E15 must return branch answers for assembly, even without a search."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import pandas as pd

from data_structure.ldb_data import LdbData
from data_structure.sigma_satisfied_data import SigmaSatisfiedData
from workloads.core.query_execution import QueryExecution


class AblationTest(IsolatedAsyncioTestCase):
    async def test_semantic_and_structural_answers(self):
        data = LdbData(
            df=pd.DataFrame({"id": [1, 2], "x": [0, 1], "f": [1, 0]}),
            config={
                "base_features": ["x"],
                "id_features": ["id"],
                "foreign_keys": [],
            },
        )
        predicate = SimpleNamespace(succ_cond="x > 0")
        queries = {
            "filter": SimpleNamespace(Ps=[predicate], selected=["id"]),
            "struct": SimpleNamespace(Ps=[], selected=["id"]),
        }
        scope = SigmaSatisfiedData(
            [{q: SigmaSatisfiedData.new_record(data) for q in queries}]
        )
        for name, record in scope[0].items():
            record["labels"] = pd.Series([name == "struct", True])
            record["candidate_size"] = 2
        manager = SimpleNamespace(
            sigma_satisfied_data=scope,
            eval_query_quality=scope.eval_query_quality,
            coresets=scope[0],
            trimmed_feature_names=["f"],
            per_query_trimmed_names={},
            enriched_features={"filter": [SimpleNamespace(target_col="f")]},
        )
        client = AsyncMock()
        client.invoke_parallel.return_value = [
            SimpleNamespace(value=v) for v in [True, False]
        ]
        executor = QueryExecution(
            None, manager, queries, {}, client, [1], 5, 20, 0.2
        )
        executor._propagate_and_extract_rules = Mock(
            return_value=([pd.Series([1, 0])], [[("x", 0, ">")]], False)
        )
        for rewrite, matched in [(True, 2), (False, 1)]:
            with self.subTest(rewrite=rewrite), patch("builtins.print"):
                keys, frames, trace = await executor.execute_queries(
                    rewrite, not rewrite
                )
                self.assertEqual(keys["filter"], {(matched,)})
                self.assertEqual(keys["struct"], {(1,), (2,)})
                for name in queries:
                    metrics = trace[0]["trans_eval"][name]
                    self.assertIs(metrics, trace[0][name]["trans_eval"])
                    self.assertIs(frames[name], metrics["retrieved_frame"])
                    ids = {t[0] for t in keys[name]}
                    self.assertEqual(set(frames[name].id), ids)
        client.invoke_parallel.assert_awaited_once()
