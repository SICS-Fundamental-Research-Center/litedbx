"""Cold runs can share work with their own probe but never with other runs."""

import copy
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from data_structure import LdbDataManager, PopulationSpec, SemanticDedupResponse
from workloads.core.feature_pipeline import FeaturePipeline


class ColdTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch("data_structure.feature_store.DEFAULT_ROOT", self.root)
        )
        self.enterContext(patch.dict(os.environ, LDB_FEATURE_STORE="1"))
        self.manager = LdbDataManager.__new__(LdbDataManager)
        self.manager.data_dir = "sample"
        self.manager.coresets = {}
        self.spec = PopulationSpec(
            source_col="text",
            source_modality="Text",
            target_col="a",
            prompt="Is it red?",
            feature_type="bool",
        )

    def test_feature_store_lifetime(self):
        m = self.manager
        m.begin_build(True)
        fp = m.feature_store.feature_fingerprint(self.spec, {}, False)
        m.feature_store.record(fp, self.spec, {}, False, {"1": True}, 1.0)
        m.begin_build(False)
        probe = copy.deepcopy(m)
        self.assertEqual(m.feature_store.lookup(fp, ["1"]).missing, ["1"])
        m.feature_store.record(fp, self.spec, {}, False, {"1": False}, 1.0)
        m.begin_build(False)
        self.assertEqual(m.feature_store.lookup(fp, ["1"]).missing, ["1"])
        probe_value = probe.feature_store.lookup(fp, ["1"]).values["1"]
        self.assertEqual(probe_value, "False")
        m.begin_build(True)
        self.assertEqual(m.feature_store.lookup(fp, ["1"]).values["1"], "True")

    async def test_dedup_probe_reuses_only_its_live_build(self):
        client = Mock(config={})
        client.get_usage_statistics.return_value = {}
        client.invoke.side_effect = [
            SemanticDedupResponse(groups=[]),
            SemanticDedupResponse(groups=[["a", "b"]]),
        ]
        other = self.spec.model_copy(
            update={"target_col": "b", "prompt": "Red?"}
        )
        m = self.manager
        m.enriched_features = {"Q1": [self.spec], "Q2": [other]}

        async def review(manager, warm):
            pipeline = FeaturePipeline(
                manager,
                {},
                self.root,
                client,
                [{"feature_space_dedup": defaultdict(float)}],
                20,
                5,
                10,
                True,
                enable_cache=warm,
            )
            return await pipeline.dedup_feature_space_across_branches()

        m.begin_build(True)
        self.assertEqual((await review(m, True))["semantic_groups"], [])
        m.begin_build(False)
        probe = copy.deepcopy(m)
        original = copy.deepcopy(m.enriched_features)
        frozen = await review(probe, False)
        self.assertEqual(frozen["merge_map"], {"b": "a"})
        self.assertEqual(await review(m, False), frozen)
        m.begin_build(True)
        m.enriched_features = original
        warm_probe = await review(copy.deepcopy(m), False)
        self.assertEqual(warm_probe["semantic_groups"], [])
        self.assertEqual((await review(m, True))["semantic_groups"], [])
        self.assertEqual(client.invoke.call_count, 2)
