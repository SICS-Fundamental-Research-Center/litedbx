"""Pseudo labels control selection and prediction, never evaluation."""

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from data_structure import (
    CoresetStore,
    LdbData,
    SemCQ,
    SemPredicate,
    SigmaSatisfiedData,
)


class NoSupTest(unittest.IsolatedAsyncioTestCase):
    async def run_query(
        self, gold, use_hitl=False, structural=False, client=None
    ):
        frame = pd.DataFrame({"id": range(4), "sound": ["a", "b", "c", "d"]})
        config = {
            "base_features": [],
            "id_features": ["id"],
            "foreign_keys": [],
        }
        record = SigmaSatisfiedData.new_record(LdbData(df=frame, config=config))
        record.update(labels=pd.Series(gold), candidate_size=len(frame))
        sigma = SigmaSatisfiedData([{"Q": record}])
        store = CoresetStore()
        predicate = SemPredicate("sound", "Audio", "match", "match?")
        args = dict(
            queries={"Q": SemCQ(["id"], [], [] if structural else [predicate])},
            sigma_satisfied_data=sigma,
            use_hitl=use_hitl,
            llm_client=client,
            ckpt_root=Path("."),
            enable_cache=False,
        )
        selections = await store.acquire_annotation(b_lab=2, seed=42, **args)
        await store.init_coreset(
            annotation_selections=selections, complete_config=config, **args
        )
        return selections, sigma

    async def test_gold_does_not_change_sample_or_answers(self):
        # Seed 42 samples IDs 1 and 3. The second gold set would trigger
        # resampling if noSup inspected gold instead of the acquired labels.
        proxy = pd.Series([False, True, False, False])
        with patch(
            "data_structure.coreset.acquire_pseudo_labels_by_llm",
            return_value=proxy,
        ):
            for positive in (1, 2, 3):
                gold = [i == positive for i in range(4)]
                selections, sigma = await self.run_query(gold)
                self.assertEqual(set(selections["Q"].indices), {1, 3})
                result = sigma.eval_query_quality(
                    "Q", ["id"], 0, [pd.Series([False, False])]
                )
                self.assertEqual(result["retrieved_data"], {(1,)})
                self.assertEqual(result["retrieved_frame"]["id"].tolist(), [1])
                self.assertEqual(result["f1"], 1.0 if positive == 1 else 0.0)
                self.assertEqual(result["FN"], int(positive != 1))
                self.assertEqual(result["FP"], int(positive != 1))

    async def test_paired_source_only_sends_sampled_tuples(self):
        client = Mock(config={})
        gold = [True, False, False, False]  # The initial sample is one class.
        with (
            patch.dict(os.environ, LDB_MATCHED_LABELS="1"),
            patch.object(
                LdbData,
                "sem_map",
                return_value=pd.Series([True, False], index=[1, 3]),
            ) as label,
        ):
            human, _ = await self.run_query(gold, use_hitl=True)
            pseudo, sigma = await self.run_query(gold, client=client)
        label.assert_awaited_once()
        kwargs = label.await_args.kwargs
        self.assertTrue(kwargs["is_remote"])
        self.assertEqual(list(kwargs["row_subset"]), list(human["Q"].indices))
        self.assertEqual(list(pseudo["Q"].indices), list(human["Q"].indices))
        self.assertEqual(sigma[0]["Q"]["selected_data"].id.tolist(), [1])

    async def test_human_and_structural_bypass(self):
        _, sigma = await self.run_query([False] * 3 + [True], use_hitl=True)
        result = sigma.eval_query_quality(
            "Q", ["id"], 0, [pd.Series([False] * 2)]
        )
        self.assertEqual(result["retrieved_data"], {(3,)})
        self.assertEqual(result["f1"], 1.0)
        _, sigma = await self.run_query([True] * 4, structural=True)
        result = sigma.eval_query_quality(
            "Q", ["id"], 0, [pd.Series([True] * 2)]
        )
        self.assertEqual(result["TP"], 4)
