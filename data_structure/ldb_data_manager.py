# pylint: disable=duplicate-code
"""LiteDBX data lifecycle manager."""

import copy
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from llm import LdbLLMClient

from .annotation_sampling import AnnotationSelection
from .coreset import CoresetStore
from .data_stream import DataStream
from .feature_store import FeatureStore
from .ldb_data import LdbData
from .llm_resp_templates import PopulationSpec
from .sem_query import Predicate, SemCQ
from .sigma_satisfied_data import SigmaSatisfiedData


class LdbDataManager:  # pylint: disable=too-many-instance-attributes
    """Manage LiteDBX data streams, Sigma-filtered data, and coresets."""

    STREAM_SEED = 42

    def __init__(
        self,
        data_dir: str,
        scenario: str,
        queries: dict[str, SemCQ],
        llm_client: LdbLLMClient,
        dynamic_steps: list[float],
    ):
        self.data_dir = data_dir
        self.scenario = scenario
        self.complete_dataset = LdbData(data_dir=data_dir)
        self.queries = queries
        self.llm_client = llm_client
        self.dynamic_steps = dynamic_steps
        # Global feature store keyed by the data directory (user order
        # 2026-12-03): store-first population, never materialize twice.
        self.feature_store = FeatureStore.for_data_dir(data_dir)
        self.dedup_reviews: dict[str, list[list[str]]] = {}
        self.persist_dedup_reviews: bool | None = None

        self.data_stream = DataStream()
        self.stream_order: list[int] | None = None
        self.sigma_satisfied_data = SigmaSatisfiedData()
        self.coresets = CoresetStore()

        self.enriched_features: dict[str, list[PopulationSpec]] = {}
        self.relevant_base_features: dict[str, list[str]] = {}
        self.trimmed_feature_names: list[str] = []
        # Global-pooled trim (user order 2026-12-02): each branch's
        # relevance window into the shared pool ranking, in pool order.
        self.per_query_trimmed_names: dict[str, list[str]] | None = None
        # Cross-branch vote ranking of the same pool (voting arm): the
        # cutoff varies by run, the ranking is computed once.
        self.voting_feature_names: list[str] | None = None
        # Ballot counts by feature name from the same voting pass (user
        # order 2026-12-05): consumed by the selection tie-break as the
        # sharing metric ("greater sharing" = more branch ballots).
        self.feature_votes: dict[str, int] | None = None
        # Rewrite-selection caliber: "quality" = per-query window argmin
        # capped at b_se (default); "single_k" = one shared prefix of the
        # given length for every query, no per-query enumeration (voting
        # arm / fixed-prefix probes).
        self.selection_mode: dict = {"mode": "quality", "single_k": None}
        self.rewrite_rules: dict[str, dict] = {}

        self.ckpt_path = self._default_ckpt_path()
        self.annotation_ckpt_path = self._default_annotation_ckpt_path()
        self._ensure_ckpt_path()
        self.annotation_ckpt_path.mkdir(parents=True, exist_ok=True)

    def __deepcopy__(self, memo):
        """Deep-copy mutable training state, sharing services within a build.

        ``llm_client`` is a shared service holding non-copyable members
        (the ``litellm`` module, an ``asyncio.Semaphore``, and
        instructor-wrapped callables). The probe must also see the exact
        materialized values and review decisions of its parent build.
        """
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            if key in {"llm_client", "feature_store", "dedup_reviews"}:
                setattr(new, key, value)
            else:
                setattr(new, key, copy.deepcopy(value, memo))
        return new

    # ------------------------------------------------------------------
    # Public workflow API
    # ------------------------------------------------------------------

    def begin_build(self, enable_cache: bool) -> None:
        """Isolate cold builds while retaining branch and probe reuse."""
        self.dedup_reviews = {}
        self.persist_dedup_reviews = enable_cache
        if enable_cache:
            self.feature_store = FeatureStore.for_data_dir(self.data_dir)
        else:
            root = TemporaryDirectory(prefix="litedbx-features-")
            self.feature_store = FeatureStore.for_data_dir(
                self.data_dir, root=root.name
            )
            # Keep the directory alive until the last snapshot releases it.
            weakref.finalize(self.feature_store, root.cleanup)

    def init_data_stream(self) -> None:
        """Build data stream partitions from the complete dataset."""
        self.data_stream.init(
            complete_dataset=self.complete_dataset,
            dynamic_steps=self.dynamic_steps,
            seed=self.STREAM_SEED,
            order=self.stream_order,
        )

    def init_sigma_satisfied_data(self) -> None:
        """Retrieve Sigma-satisfied data and initialize ground-truth labels."""
        self.sigma_satisfied_data.initialize(
            data_stream=self.data_stream,
            queries=self.queries,
            complete_config=self.complete_dataset.config,
            data_dir=self.data_dir,
        )

    def refine_sigma_satisfied_data(
        self, q_name: str, ucq: list[list[Predicate]]
    ) -> None:
        """Refine Sigma-satisfied data for one query across streams."""
        self.sigma_satisfied_data.refine(
            q_name=q_name,
            ucq=ucq,
            queries=self.queries,
            complete_config=self.complete_dataset.config,
            data_dir=self.data_dir,
        )

    async def acquire_annotation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        b_lab: int,
        seed: int = 42,
        use_hitl: bool = True,
        enable_cache: bool = True,
        retry_single_class: bool = True,
    ) -> dict[str, AnnotationSelection]:
        """Acquire labels."""
        return await self.coresets.acquire_annotation(
            queries=self.queries,
            sigma_satisfied_data=self.sigma_satisfied_data,
            llm_client=self.llm_client,
            ckpt_root=self.ckpt_path,
            pseudo_ckpt_root=self.annotation_ckpt_path,
            b_lab=b_lab,
            seed=seed,
            use_hitl=use_hitl,
            enable_cache=enable_cache,
            retry_single_class=retry_single_class,
        )

    async def init_coreset(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        annotation_selections: dict[str, AnnotationSelection],
        use_hitl: bool = True,
        enable_cache: bool = True,
    ) -> None:
        """Initialize query coresets."""
        await self.coresets.init_coreset(
            queries=self.queries,
            sigma_satisfied_data=self.sigma_satisfied_data,
            annotation_selections=annotation_selections,
            complete_config=self.complete_dataset.config,
            llm_client=self.llm_client,
            ckpt_root=self.ckpt_path,
            pseudo_ckpt_root=self.annotation_ckpt_path,
            use_hitl=use_hitl,
            enable_cache=enable_cache,
        )

    async def sync_coreset_features(
        self,
        q_name: str,
        tag: str = "",
        enable_cache: bool = True,
        is_remote: bool = False,
    ) -> dict:
        """Synchronize enriched features for one query coreset."""
        return await self.coresets.sync_features(
            q_name=q_name,
            enriched_features=self.enriched_features,
            llm_client=self.llm_client,
            ckpt_root=self.ckpt_path,
            tag=tag,
            enable_cache=enable_cache,
            is_remote=is_remote,
            feature_store=self.feature_store,
        )

    async def sync_sigma_satisfied_data_features(
        self,
        q_name: str,
        tag: str = "",
        stream_idx: int = 0,
        enable_cache: bool = True,
        is_remote: bool = False,
    ) -> dict:
        """Synchronize enriched features for one Sigma-satisfied dataset."""
        return await self.sigma_satisfied_data.sync_features(
            q_name=q_name,
            stream_idx=stream_idx,
            enriched_features=self.enriched_features,
            llm_client=self.llm_client,
            ckpt_root=self.ckpt_path,
            tag=tag,
            enable_cache=enable_cache,
            is_remote=is_remote,
            feature_store=self.feature_store,
        )

    def eval_query_quality(
        self,
        q_name: str,
        selected_cols: list[str],
        stream_idx: int,
        pred_labels: list[pd.Series],
    ) -> dict:
        """Evaluate predicted labels against query ground truth."""
        return self.sigma_satisfied_data.eval_query_quality(
            q_name=q_name,
            selected_cols=selected_cols,
            stream_idx=stream_idx,
            pred_labels=pred_labels,
        )

    # ------------------------------------------------------------------
    # Checkpoint API
    # ------------------------------------------------------------------

    def set_ckpt_path(self, path: Path) -> None:
        """Set the checkpoint root and ensure it exists."""
        self.ckpt_path = Path(path)
        self._ensure_ckpt_path()

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _default_ckpt_path(self) -> Path:
        """Return the default checkpoint root for this data manager."""
        return (
            Path(__file__).parent.parent
            / ".data_ckpt"
            / self.scenario
            / "_".join(str(step) for step in self.dynamic_steps)
        )

    def _default_annotation_ckpt_path(self) -> Path:
        """Return a cache root shared across labeling-budget variants."""
        return (
            Path(__file__).parent.parent
            / ".data_ckpt"
            / "annotation_cache"
            / self.scenario
            / "_".join(str(step) for step in self.dynamic_steps)
        )

    def _ensure_ckpt_path(self) -> None:
        """Ensure the manager checkpoint root exists."""
        self.ckpt_path.mkdir(parents=True, exist_ok=True)
