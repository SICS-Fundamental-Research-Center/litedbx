# pylint: disable=missing-class-docstring,logging-fstring-interpolation
# pylint: disable=duplicate-code,missing-function-docstring
# pylint: disable=unspecified-encoding,unused-argument,invalid-name
# pylint: disable=too-many-locals,too-many-instance-attributes
# pylint: disable=too-many-arguments,too-many-positional-arguments
"""Feature-space and coreset pipeline helpers."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, cast

from data_structure import (
    FeatureRefinementResponse,
    LdbDataManager,
    PopulationSpec,
    SemanticDedupResponse,
    SemCQ,
)
from llm import PROMPTS, LdbLLMClient
from workloads.utils import (
    class_balanced_sample_weights,
    compute_feature_importance,
    encode_features,
)

from .feature_selection import (
    _feature_names,
    select_feature_groups_global_pooled,
)
from .semantic_features import (
    budget_feature_key,
    ensure_semantic_features,
    feature_key,
    required_feature_keys,
)

logger = logging.getLogger(__name__)

STABLE_FEATURE_GENERATION_SCHEMA = 11


class FeaturePipeline:
    """Methods for feature construction, materialization, and trimming."""

    def __init__(
        self,
        data_manager: LdbDataManager,
        queries: dict[str, SemCQ],
        ckpt_path: Path,
        llm_client: LdbLLMClient,
        usage_statistics: list[dict[str, Any]],
        b_lab: int,
        b_se: int,
        b_fs: int,
        enable_hitl: bool,
        enable_cache: bool = True,
    ) -> None:
        self.data_manager = data_manager
        self.queries = queries
        self.CKPT_path = ckpt_path
        self.llm_client = llm_client
        self.usage_statistics = usage_statistics
        self.b_lab = b_lab
        self.b_se = b_se
        self.b_fs = b_fs
        self.enable_hitl = enable_hitl
        self.enable_cache = enable_cache

    def update_statistics(self, key: str, value: dict[str, Any]) -> None:
        assert key in self.usage_statistics[0], f"Invalid statistics key: {key}"
        for stat_key, stat_value in value.items():
            self.usage_statistics[0][key][stat_key] += stat_value

    def _stable_feature_space_context_key(
        self, q_name: str, feature_budget: int
    ) -> str:
        """Fingerprint a query-only feature proposal."""
        digest = hashlib.sha1()
        digest.update(
            json.dumps(
                {
                    "schema": STABLE_FEATURE_GENERATION_SCHEMA,
                    "feature_budget": feature_budget,
                    "query_predicates": [
                        {
                            "field": predicate.field,
                            "modality": predicate.modality,
                            "prompt": predicate.prompt,
                        }
                        for predicate in self.queries[q_name].Ps
                    ],
                    "remote_models": self.llm_client.config.get(
                        "REMOTE_MODELS", {}
                    ),
                    "inference": {
                        key: self.llm_client.config.get(key)
                        for key in (
                            "max_tokens",
                            "top_p",
                            "temperature",
                            "random_seed",
                        )
                    },
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        return digest.hexdigest()

    def _stable_feature_space_cache_path(
        self, q_name: str, feature_budget: int
    ) -> Path:
        """Return the shared query-only proposal cache path."""
        context_key = self._stable_feature_space_context_key(
            q_name, feature_budget
        )
        return (
            self.data_manager.annotation_ckpt_path
            / "feature_spaces"
            / q_name
            / f"{context_key}.json"
        )

    async def construct_feature_space(self) -> None:
        for q_name, sem_cq in self.queries.items():
            ckpt_path = self.CKPT_path / q_name / "feature_space.json"
            ckpt_usage_path = (
                self.CKPT_path / q_name / "usage_feature_space.json"
            )
            ckpt_context_path = (
                self.CKPT_path / q_name / "feature_space_context.json"
            )
            context_key = self._stable_feature_space_context_key(
                q_name, self.b_fs
            )
            cached_context_key = None
            if self.enable_cache and ckpt_context_path.exists():
                with open(ckpt_context_path) as context_file:
                    cached_context_key = json.load(context_file).get("key")

            if (
                self.enable_cache
                and ckpt_path.exists()
                and ckpt_usage_path.exists()
                and cached_context_key == context_key
            ):
                with open(ckpt_path) as f:
                    feature_space = json.load(f)
                with open(ckpt_usage_path) as f:
                    usage_statistics = json.load(f)
                logger.info(
                    "Loaded feature space from checkpoint for query %s.",
                    q_name,
                )
                cached_features = [
                    PopulationSpec(**spec) for spec in feature_space
                ]
                self.data_manager.enriched_features[q_name] = (
                    ensure_semantic_features(
                        q_name=q_name,
                        query=sem_cq,
                        feature_space=cached_features,
                    )
                )
                self.update_statistics("feature_space_init", usage_statistics)
                continue

            if self.enable_cache and (
                ckpt_path.exists() or ckpt_usage_path.exists()
            ):
                logger.warning(
                    "Ignoring feature-space checkpoint for query %s because "
                    "its annotation context does not match.",
                    q_name,
                )

            (
                feature_space,
                usage_statistics,
            ) = await self._initialize_feature_space(
                q_name=q_name,
                sem_cq=sem_cq,
                feature_budget=self.b_fs,
            )
            self.data_manager.enriched_features[q_name] = feature_space
            self.update_statistics("feature_space_init", usage_statistics)
            self.llm_client.reset_usage_statistics()
            if self.enable_cache:
                with open(ckpt_usage_path, "w") as f:
                    json.dump(usage_statistics, f, indent=2)
                with open(ckpt_context_path, "w") as context_file:
                    json.dump({"key": context_key}, context_file, indent=2)

        self.spec_unify_report = self.unify_feature_specs_across_branches()
        if self.spec_unify_report["unified"]:
            logger.info(
                "Cross-branch spec unification: %d duplicate proposals adopt the "
                "first branch's prompt (%d target columns).",
                self.spec_unify_report["unified"],
                len(self.spec_unify_report["columns"]),
            )

        if self.enable_cache:
            for q_name in self.queries:
                ckpt_path = self.CKPT_path / q_name / "feature_space.json"
                feature_space = self.data_manager.enriched_features[q_name]
                with open(ckpt_path, "w") as f:
                    json.dump(
                        [spec.model_dump() for spec in feature_space],
                        f,
                        indent=2,
                    )
                logger.info(
                    "Saved feature space and usage statistics to checkpoint "
                    "for query %s.",
                    q_name,
                )

    def unify_feature_specs_across_branches(self) -> dict:
        """One prompt per target column across the branches of a joint build.

        Each branch words its proposals independently, so the same attribute
        proposed by two branches carries two prompts = two store fingerprints,
        and the candidate-stage materialisation (which runs before the
        cross-branch dedup) pays for it once per branch.  Adopting the first
        branch's prompt for every later branch lets the feature store serve
        the duplicates (user order 2026-12-27: cross-query duplicates must be
        reused inside the build).  source_col stays each branch's own; predicate
        labels (hash names) are left alone.
        """
        if len(self.queries) <= 1:
            return {"unified": 0, "columns": []}
        enriched = self.data_manager.enriched_features
        canonical: dict[tuple, PopulationSpec] = {}
        unified = 0
        for q_name in self.queries:
            kept: list[PopulationSpec] = []
            for spec in enriched[q_name]:
                if self._is_predicate_label(spec.target_col):
                    kept.append(spec)
                    continue
                key = (spec.target_col, spec.source_modality, spec.feature_type)
                first = canonical.get(key)
                if first is None:
                    canonical[key] = spec
                    kept.append(spec)
                    continue
                unified += 1
                kept.append(spec if spec.prompt == first.prompt else spec.model_copy(update={"prompt": first.prompt}))
            enriched[q_name] = kept
        return {"unified": unified, "columns": sorted({k[0] for k in canonical})}

    async def sync_coreset_features(self, tag: str = "") -> None:
        """Materialize candidate features only on released annotations."""
        for q_name in self.queries:
            stat = await self.data_manager.sync_coreset_features(
                q_name, tag=tag, enable_cache=self.enable_cache
            )
            self.update_statistics("materialize_labeled_full", stat)
            self.llm_client.reset_usage_statistics()

    # ------------------------------------------------------------------
    # Cross-branch semantic dedup
    # ------------------------------------------------------------------

    _DEDUP_CLUSTER_CHUNK = 12

    @staticmethod
    def _is_predicate_label(target_col: str) -> bool:
        """Sigma predicate-label features (engine-generated hash names).

        These columns are populated by the predicate annotation pipeline,
        NOT by feature extraction — their values live on a different
        (often weaker) pipeline than proposed features, so they must
        never be merged with (or absorb) a proposed feature of the same
        concept.
        """
        return target_col.startswith("llm_label_semantic_")

    @staticmethod
    def _canonical_target(targets: list[str]) -> str:
        """Pick the canonical column for a merge group.

        Lexicographically smallest name keeps the choice seed-stable.
        (Predicate-label columns never reach this function — they are
        excluded from dedup entirely.)
        """
        return min(targets)

    def _dedup_pool_fingerprint(
        self, pool: dict[tuple, list[PopulationSpec]]
    ) -> str:
        """Fingerprint the reviewed pool plus the inference stack."""
        payload = {
            "features": [
                {
                    "key": list(key),
                    "targets": sorted(spec.target_col for spec in specs),
                    "source_col": specs[0].source_col,
                    "prompt": specs[0].prompt,
                    "feature_type": specs[0].feature_type,
                }
                for key, specs in sorted(
                    pool.items(), key=lambda item: sorted(map(str, item[0]))
                )
            ],
            "models": self.llm_client.config.get("REMOTE_MODELS", {}),
            "inference": {
                key: self.llm_client.config.get(key)
                for key in (
                    "max_tokens",
                    "top_p",
                    "temperature",
                    "random_seed",
                )
            },
        }
        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha1(serialized.encode("utf-8")).hexdigest()

    def _build_dedup_review_prompt(
        self,
        source_col: str,
        feature_type: str,
        entries: list[dict[str, str]],
    ) -> str:
        lines = "\n".join(
            f"- target_col={entry['target_col']} "
            f"source_col={entry['source_col']} "
            f"type={entry['feature_type']} prompt=<{entry['prompt']}>"
            for entry in entries
        )
        return (
            "You are reviewing the candidate semantic features proposed "
            "independently for the queries of one workload. Because each "
            "query proposed features on its own, the SAME concept may "
            "appear more than once with slightly different wordings.\n\n"
            f"All features below read the same source column "
            f"'{source_col}' and share the feature type "
            f"'{feature_type}':\n{lines}\n\n"
            "Decide which entries extract the SAME semantic concept — "
            "the same information about a row — and differ only in "
            "wording. Do NOT merge features that capture different "
            "aspects, scopes, or thresholds of a concept; a stricter "
            "variant (e.g. 'romantic comedy' vs 'comedy') is a different "
            "feature. When in doubt, keep features separate.\n\n"
            "Return groups of target_col values to merge; every group "
            "must list two or more target_col values that all appear in "
            "the list above. Return an empty list when no two features "
            "are the same concept."
        )

    async def dedup_feature_space_across_branches(self) -> dict:
        """Merge same-concept features across branches before trimming.

        Literal identity ((source_col, normalized prompt, type) hashing)
        already unifies verbatim duplicates, so this pass only reviews
        same-source clusters that literal hashing cannot see. One LLM
        review per cluster merges slightly-different wordings of the
        same concept onto one canonical target column. Must run after
        every branch materialized its coreset candidates and BEFORE
        rank-and-trim, so the final full materialization never pays for
        a duplicate.
        """
        enriched = self.data_manager.enriched_features
        usage_statistics = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cost": 0.0,
            "completion_cost": 0.0,
            "total_cost": 0.0,
        }

        # Step 1 — literal merge groups: same feature_key, several names.
        # Predicate-label columns are excluded from dedup entirely: they
        # may describe the same concept as a proposal, but their values
        # come from the predicate pipeline — merging in either direction
        # silently swaps a strong extraction for a weak label (or breaks
        # the predicate's own feature), so both must coexist.
        pool: dict[tuple, list[PopulationSpec]] = {}
        for feature_space in enriched.values():
            for spec in feature_space:
                if self._is_predicate_label(spec.target_col):
                    continue
                pool.setdefault(feature_key(spec), []).append(spec)
        before_targets = {
            spec.target_col
            for specs in pool.values()
            for spec in specs
        }
        literal_merge_map: dict[str, str] = {}
        canonical_specs: dict[str, PopulationSpec] = {}
        for specs in pool.values():
            targets = list(
                dict.fromkeys(spec.target_col for spec in specs)
            )
            canonical = self._canonical_target(targets)
            canonical_specs[canonical] = next(
                spec for spec in specs if spec.target_col == canonical
            )
            for target in targets:
                if target != canonical:
                    literal_merge_map[target] = canonical

        # Step 2 — semantic review over same-source clusters that remain
        # distinct after the literal pass. Cached by pool fingerprint.
        clusters: dict[tuple[str, str], list[PopulationSpec]] = {}
        for specs in pool.values():
            representative = specs[0]
            clusters.setdefault(
                (
                    representative.source_col,
                    representative.feature_type,
                ),
                [],
            ).append(representative)
        fingerprint = self._dedup_pool_fingerprint(pool)
        cache_path = self.CKPT_path / "dedup_cache" / f"{fingerprint}.json"
        # Read the fingerprint cache even when this pipeline disables
        # caching (the certificate probe): the fingerprint pins pool +
        # models + inference params, so a hit is always this pool's
        # review — reusing it guarantees the probe applies the SAME
        # merge map as the live run instead of re-rolling the review.
        if cache_path.exists():
            with open(cache_path) as cache_file:
                cached = json.load(cache_file)
            semantic_groups = cached["groups"]
        else:
            semantic_groups = []
            for (source_col, feature_type), members in sorted(
                clusters.items()
            ):
                if len(members) < 2:
                    continue
                entries = [
                    {
                        "target_col": spec.target_col,
                        "source_col": spec.source_col,
                        "feature_type": spec.feature_type,
                        "prompt": spec.prompt,
                    }
                    for spec in members
                ]
                for start in range(0, len(entries), self._DEDUP_CLUSTER_CHUNK):
                    chunk = entries[start : start + self._DEDUP_CLUSTER_CHUNK]
                    if len(chunk) < 2:
                        continue
                    response = cast(
                        SemanticDedupResponse,
                        self.llm_client.invoke(
                            modality="Text",
                            is_remote=True,
                            prompt=self._build_dedup_review_prompt(
                                source_col, feature_type, chunk
                            ),
                            response_model=SemanticDedupResponse,
                        ),
                    )
                    for key, value in (
                        self.llm_client.get_usage_statistics().items()
                    ):
                        usage_statistics[key] += value
                    self.llm_client.reset_usage_statistics()
                    known = {entry["target_col"] for entry in chunk}
                    semantic_groups.extend(
                        group
                        for group in response.groups
                        if set(group) <= known
                    )
            if self.enable_cache:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "w") as cache_file:
                    json.dump({"groups": semantic_groups}, cache_file)
        self.update_statistics("feature_space_dedup", usage_statistics)

        merge_map = dict(literal_merge_map)
        for group in semantic_groups:
            canonical = self._canonical_target(group)
            # Group members passed the `set(group) <= known` filter, so
            # the canonical target always has a spec in the pool — a
            # missing match is an invariant break and must crash loudly,
            # never seed canonical_specs with None (Step 3 would then
            # deploy a None spec instead of falling back).
            if canonical not in canonical_specs:
                canonical_specs[canonical] = next(
                    spec
                    for specs in pool.values()
                    for spec in specs
                    if spec.target_col == canonical
                )
            for target in group:
                if target != canonical:
                    merge_map[target] = canonical

        # Step 3 — rewrite every branch's feature space onto canonical
        # names, materializing the canonical column where a branch only
        # proposed a merged alias.
        if merge_map:
            for q_name, feature_space in enriched.items():
                rewritten: dict[str, PopulationSpec] = {}
                for spec in feature_space:
                    canonical = merge_map.get(
                        spec.target_col, spec.target_col
                    )
                    rewritten[canonical] = canonical_specs.get(
                        canonical, spec
                    )
                enriched[q_name] = list(rewritten.values())
            for q_name in self.data_manager.coresets:
                await self.data_manager.sync_coreset_features(
                    q_name, tag="dedup", enable_cache=self.enable_cache
                )

        after_targets = {
            spec.target_col
            for feature_space in enriched.values()
            for spec in feature_space
        }
        report = {
            "before_unique_targets": len(before_targets),
            "after_unique_targets": len(after_targets),
            "literal_merges": len(literal_merge_map),
            "semantic_merges": len(merge_map) - len(literal_merge_map),
            "merge_map": merge_map,
            "semantic_groups": semantic_groups,
        }
        with open(self.CKPT_path / "dedup_report.json", "w") as report_file:
            json.dump(report, report_file, indent=2)
        logger.info(
            "Cross-branch dedup: %s -> %s unique features "
            "(%s literal, %s semantic merges).",
            report["before_unique_targets"],
            report["after_unique_targets"],
            report["literal_merges"],
            report["semantic_merges"],
        )
        return report

    def _voting_pool_ranking(
        self,
        features_by_query: dict[str, list[PopulationSpec]],
        importance_by_query: dict[str, dict[str, float]],
        required_exact_keys: set,
    ) -> list[str]:
        """Rank the pooled features by cross-branch votes (user order
        2026-12-02): every branch votes for its own top-``b_se`` logical
        features by importance; features rank by (votes, mean normalized
        importance among voters, mean raw importance among voters). This
        is the R1.D1.1 counting rule, applied once for a fixed per-branch
        ballot of ``b_se`` — the cutoff (first ``b_se * t``) varies later,
        the ranking does not.
        """
        specs_by_key: dict[tuple, list[PopulationSpec]] = {}
        raw_by_query: dict[str, dict[tuple, float]] = {}
        normalized_by_query: dict[str, dict[tuple, float]] = {}
        for q_name, feature_space in features_by_query.items():
            raw: dict[tuple, float] = {}
            for spec in feature_space:
                key = budget_feature_key(spec, required_exact_keys)
                specs_by_key.setdefault(key, []).append(spec)
                raw[key] = max(
                    raw.get(key, 0.0),
                    importance_by_query[q_name].get(spec.target_col, 0.0),
                )
            raw_by_query[q_name] = raw
            branch_max = max(raw.values(), default=0.0)
            normalized_by_query[q_name] = (
                {key: value / branch_max for key, value in raw.items()}
                if branch_max > 0
                else dict.fromkeys(raw, 0.0)
            )

        votes: dict[tuple, int] = dict.fromkeys(specs_by_key, 0)
        voters: dict[tuple, list[str]] = {key: [] for key in specs_by_key}
        for q_name, raw in raw_by_query.items():
            own = [key for key, value in raw.items() if value > 0.0]
            own.sort(key=lambda key: (-raw[key], str(key)))
            for key in own[: self.b_se]:
                votes[key] += 1
                voters[key].append(q_name)

        def rank_key(key: tuple) -> tuple:
            mean_norm = (
                sum(
                    normalized_by_query[q][key]
                    for q in voters[key]
                )
                / len(voters[key])
                if voters[key]
                else 0.0
            )
            mean_raw = (
                sum(raw_by_query[q][key] for q in voters[key])
                / len(voters[key])
                if voters[key]
                else 0.0
            )
            return (-votes[key], -mean_norm, -mean_raw, str(key))

        ranked_keys = sorted(specs_by_key, key=rank_key)
        # Persist the ballots by feature name:
        # the tie-break sharing metric consumes the same votes that
        # rank the voting arm, so "greater sharing" and the voting
        # baseline share one notion of cross-branch popularity.
        self.data_manager.feature_votes = {
            spec.target_col: votes[key]
            for key in specs_by_key
            for spec in specs_by_key[key]
        }
        return _feature_names(ranked_keys, specs_by_key)

    async def rank_and_trim_feature_space(self) -> None:
        ckpt_path = self.CKPT_path / "ranked_feature_space.json"

        importance_by_query: dict[str, dict[str, float]] = {}
        for q_name, coreset in self.data_manager.coresets.items():
            external_features = list(
                dict.fromkeys(
                    spec.target_col
                    for spec in self.data_manager.enriched_features[q_name]
                )
            )
            observed_size = coreset["observed_size"]
            X = encode_features(
                coreset["ldb_data"].df.loc[:, external_features]
            ).iloc[:observed_size]
            Y = coreset["labels"].iloc[:observed_size].astype(int)
            importance_weights = class_balanced_sample_weights(
                labels=Y,
                base_weight=coreset["annotation_weights"].iloc[:observed_size],
            )
            importance_by_query[q_name] = dict(
                compute_feature_importance(
                    X, Y, sample_weight=importance_weights
                ).itertuples(index=False)
            )

        # Global pooled trim: one workload-wide
        # ranking under a pooled budget of b_se * n_branches; each branch
        # then keeps a relevance window into the pooled ranking, and the
        # rewrite enumerates at most b_se prefixes inside its window.
        pool_budget = self.b_se * len(self.data_manager.enriched_features)
        selection = select_feature_groups_global_pooled(
            features_by_query=self.data_manager.enriched_features,
            importance_by_query=importance_by_query,
            required_exact_keys=required_feature_keys(self.queries),
            pool_budget=pool_budget,
            per_query_budget=self.b_se,
        )
        voting_ranking = self._voting_pool_ranking(
            features_by_query=self.data_manager.enriched_features,
            importance_by_query=importance_by_query,
            required_exact_keys=required_feature_keys(self.queries),
        )
        logger.info(
            "Pooled trim: %s logical features in the shared pool "
            "(budget b_se*%s=%s); per-query windows: %s",
            len(selection.selected_keys),
            len(self.data_manager.enriched_features),
            pool_budget,
            {
                q_name: len(window)
                for q_name, window in selection.windows_by_query.items()
            },
        )
        if self.enable_cache:
            with open(ckpt_path, "w") as f:
                json.dump(
                    {
                        "pool_ranking": selection.ranked_feature_names,
                        "pool": selection.selected_feature_names,
                        "windows": selection.windows_by_query,
                        "voting_ranking": voting_ranking,
                        "feature_votes": self.data_manager.feature_votes,
                    },
                    f,
                    indent=2,
                )
        self.data_manager.voting_feature_names = list(voting_ranking)

        self.data_manager.selection_mode["per_query_budget"] = self.b_se
        if getattr(self, "selection_order", "quality") == "voting":
            # Voting arm: the SAME pooled budget and the SAME positivity
            # windows as the quality arm (importance > 0 per branch);
            # only the ORDER of the pool differs -- cross-branch votes
            # instead of mean normalized importance. Cut keys that are
            # <= 0 on every branch appear in no window and drop out of
            # the pool; each branch's table is its window re-ordered
            # along the vote ranking, and deployment is the engine's
            # per-branch (<= b_se) caliber-A selection.
            window_sets = {
                q_name: set(names)
                for q_name, names in selection.windows_by_query.items()
            }
            window_union = (
                set().union(*window_sets.values())
                if window_sets else set()
            )
            self.data_manager.trimmed_feature_names = [
                name
                for name in voting_ranking
                if name in window_union
            ]
            self.data_manager.per_query_trimmed_names = {
                q_name: [
                    name
                    for name in self.data_manager.trimmed_feature_names
                    if name in window
                ]
                for q_name, window in window_sets.items()
            }
            self.data_manager.enriched_features = (
                selection.features_by_query
            )
        else:
            self.data_manager.trimmed_feature_names = (
                selection.selected_feature_names
            )
            self.data_manager.per_query_trimmed_names = dict(
                selection.windows_by_query
            )
            self.data_manager.enriched_features = (
                selection.features_by_query
            )

        for q_name in self.data_manager.coresets:
            await self.data_manager.sync_coreset_features(
                q_name, tag="trimmed", enable_cache=self.enable_cache
            )

        for q_name in self.data_manager.sigma_satisfied_data[0]:
            await self.data_manager.sync_sigma_satisfied_data_features(
                q_name,
                stream_idx=0,
                tag="trimmed",
                enable_cache=self.enable_cache,
            )

        materialized_external_features = set()
        for q_name in self.data_manager.coresets:
            ldb_data = self.data_manager.coresets[q_name]["ldb_data"]
            features = ldb_data.df.columns.tolist()
            original_schema = (
                ldb_data.base_features
                + ldb_data.id_features
                + ldb_data.foreign_keys
            )
            external_features = {
                feat for feat in features if feat not in original_schema
            }
            materialized_external_features.update(external_features)
            self.data_manager.enriched_features[q_name] = [
                spec
                for spec in self.data_manager.enriched_features[q_name]
                if spec.target_col in external_features
            ]

        self.data_manager.trimmed_feature_names = [
            feat
            for feat in self.data_manager.trimmed_feature_names
            if feat in materialized_external_features
        ]
        self.data_manager.per_query_trimmed_names = {
            q_name: [
                feat
                for feat in window
                if feat in materialized_external_features
            ]
            for q_name, window in (
                self.data_manager.per_query_trimmed_names or {}
            ).items()
        }
        if not self.data_manager.trimmed_feature_names:
            # Single-branch one-class coreset edge case: all features score 0,
            # so the floor-fallback semantic label in per_query_trimmed_names
            # may sit outside the arbitrary top-b_se pool prefix. Promote the
            # materialized floor features so downstream rewrite does not crash.
            self.data_manager.trimmed_feature_names = list(
                dict.fromkeys(
                    feat
                    for window in (
                        self.data_manager.per_query_trimmed_names or {}
                    ).values()
                    for feat in window
                )
            )

    async def _initialize_feature_space(
        self,
        q_name: str,
        sem_cq: SemCQ,
        feature_budget: int,
    ) -> tuple[list[PopulationSpec], dict]:
        usage_statistics = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cost": 0.0,
            "completion_cost": 0.0,
            "total_cost": 0.0,
        }

        return self._initialize_stable_feature_space(
            q_name=q_name,
            sem_cq=sem_cq,
            feature_budget=feature_budget,
            usage_statistics=usage_statistics,
        )

    def _initialize_stable_feature_space(
        self,
        q_name: str,
        sem_cq: SemCQ,
        feature_budget: int,
        usage_statistics: dict[str, float],
    ) -> tuple[list[PopulationSpec], dict[str, float]]:
        """Build or reuse a seed-independent semantic feature proposal."""
        cache_path = self._stable_feature_space_cache_path(
            q_name, feature_budget
        )
        if self.enable_cache and cache_path.exists():
            with open(cache_path) as cache_file:
                cached = json.load(cache_file)
            feature_space = [PopulationSpec(**spec) for spec in cached]
            logger.info(
                "Loaded stable query-only feature space for query %s.",
                q_name,
            )
            return (
                ensure_semantic_features(q_name, sem_cq, feature_space),
                usage_statistics,
            )

        feature_space = []
        existing_targets = set()
        predicate_budgets = self._predicate_feature_budgets(
            predicate_count=len(sem_cq.Ps),
            total_budget=feature_budget,
        )
        for sem_pred, predicate_budget in zip(
            sem_cq.Ps, predicate_budgets, strict=True
        ):
            derived_budget = predicate_budget - 1
            if derived_budget <= 0:
                continue
            prompt = self._build_feature_generation_prompt(
                sem_pred=sem_pred, feature_budget=derived_budget
            )
            response = cast(
                FeatureRefinementResponse,
                self.llm_client.invoke(
                    modality=sem_pred.modality,
                    is_remote=True,
                    prompt=prompt,
                    response_model=FeatureRefinementResponse,
                ),
            )
            review_prompt = self._build_feature_review_prompt(
                sem_pred=sem_pred,
                feature_budget=derived_budget,
                candidates=response.to_add,
            )
            response = cast(
                FeatureRefinementResponse,
                self.llm_client.invoke(
                    modality=sem_pred.modality,
                    is_remote=True,
                    prompt=review_prompt,
                    response_model=FeatureRefinementResponse,
                ),
            )
            redundancy_prompt = self._build_feature_redundancy_prompt(
                candidates=response.to_add
            )
            redundancy_review = cast(
                FeatureRefinementResponse,
                self.llm_client.invoke(
                    modality=sem_pred.modality,
                    is_remote=True,
                    prompt=redundancy_prompt,
                    response_model=FeatureRefinementResponse,
                    model_id=0,
                ),
            )
            redundant_targets = set(redundancy_review.to_remove)
            accepted = 0
            for spec in response.to_add:
                if accepted >= derived_budget:
                    break
                if not self._valid_derived_spec(spec, sem_pred):
                    continue
                if spec.target_col in redundant_targets:
                    continue
                if spec.target_col in existing_targets:
                    continue
                feature_space.append(spec)
                existing_targets.add(spec.target_col)
                accepted += 1
            for key, value in self.llm_client.get_usage_statistics().items():
                usage_statistics[key] += value
            self.llm_client.reset_usage_statistics()

        feature_space = ensure_semantic_features(
            q_name=q_name, query=sem_cq, feature_space=feature_space
        )
        if self.enable_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as cache_file:
                json.dump(
                    [spec.model_dump() for spec in feature_space],
                    cache_file,
                    indent=2,
                )
            logger.info(
                "Saved stable query-only feature space for query %s.", q_name
            )
        return feature_space, usage_statistics

    @staticmethod
    def _predicate_feature_budgets(
        predicate_count: int, total_budget: int
    ) -> list[int]:
        """Allocate one shared feature budget across semantic predicates."""
        if predicate_count <= 0:
            return []
        effective_budget = max(total_budget, predicate_count)
        base, remainder = divmod(effective_budget, predicate_count)
        return [
            base + (position < remainder) for position in range(predicate_count)
        ]

    @staticmethod
    def _build_feature_review_prompt(
        sem_pred, feature_budget: int, candidates: list[PopulationSpec]
    ) -> str:
        """Request a complete atomic replacement for one proposal."""
        candidate_payload = json.dumps(
            [spec.model_dump() for spec in candidates], indent=2
        )
        return (
            "Audit this query-only derived feature proposal. Reconstruct it "
            "as a complete, complementary atomic feature set.\n\n"
            f"Semantic task: {sem_pred.prompt}\n"
            f"Source field: {sem_pred.field}\n"
            f"Source modality: {sem_pred.modality}\n"
            f"Feature budget: {feature_budget}\n\n"
            f"Candidate specifications:\n{candidate_payload}\n\n"
            "Each feature must test exactly one observable cue or one set of "
            "true synonyms. Preserve every distinct observation named "
            "anywhere in the candidates, but split any feature that combines "
            "observations which can occur independently. An umbrella "
            "category, an OR-joined target name, or a prompt enumerating "
            "distinct manifestations is invalid. Use the available budget "
            "first for distinct positive ways the task can hold, then for "
            "context or exclusion evidence. Use only the semantic task and "
            "candidates; no data examples, annotations, prevalence, "
            "evaluation labels, or benchmark knowledge are available. "
            f"Return exactly {feature_budget} complete specifications in "
            "to_add and an empty to_remove list. Every source_col and "
            "source_modality must exactly match the values above. Output "
            "valid JSON only."
        )

    @staticmethod
    def _build_feature_redundancy_prompt(
        candidates: list[PopulationSpec],
    ) -> str:
        """Identify only later candidates equivalent to an earlier one."""
        candidate_payload = json.dumps(
            [spec.model_dump() for spec in candidates], indent=2
        )
        return (
            "Audit the candidate specifications below only for semantic "
            "redundancy. A later candidate is redundant when it asks the "
            "same observable question as an earlier candidate using "
            "synonyms, paraphrases, alternate terminology, or a "
            "restatement, so both should return the same value for "
            "essentially every possible source value. Related cues, "
            "correlated cues, umbrella/subtype relationships, and "
            "observations that can occur independently are not redundant. "
            "Preserve the earliest candidate in each equivalent group. "
            "Return an empty to_add list. In to_remove, return the "
            "target_col of every later redundant candidate, copied exactly. "
            "Do not rewrite, replace, merge, split, or add any feature. If "
            "there are no redundant pairs, return both lists empty. Use "
            "only these specifications; no examples, labels, prevalence, "
            "or benchmark information are available. Output valid JSON "
            "only.\n\n"
            f"Candidate specifications:\n{candidate_payload}"
        )

    @staticmethod
    def _valid_derived_spec(spec: PopulationSpec, sem_pred) -> bool:
        """Accept only executable features tied to the requested source."""
        return (
            spec.source_col == sem_pred.field
            and spec.source_modality == sem_pred.modality
            and spec.feature_type in {"bool", "float", "int"}
            and bool(spec.target_col.strip())
            and bool(spec.prompt.strip())
            and " ".join(spec.prompt.split()).casefold()
            != " ".join(sem_pred.prompt.split()).casefold()
        )

    @staticmethod
    def _build_feature_generation_prompt(sem_pred, feature_budget: int) -> str:
        """Build a query-only prompt for atomic evidence features."""
        return PROMPTS["GEN_FEAT_CANDIDATE_PROMPT"].format(
            MODALITY=sem_pred.modality,
            DESC=sem_pred.prompt,
            SOURCE_COL=sem_pred.field,
            FEATURE_BUDGET=feature_budget,
            SCHEMA_SAMPLE_SECTION="",
            PREVIOUS_FEATURES_SECTION="",
            PERFORMANCE_FEEDBACK_SECTION="",
            INSTRUCTIONS_SECTION=(
                "Decompose the semantic task into complementary, nonredundant "
                "observable evidence dimensions that are directly implied by "
                "the task and extractable from one source value. Each feature "
                "must test one atomic cue: it may group true synonyms, but "
                "must not merge distinct manifestations, relations, causes, "
                "severity levels, or alternative ways the task can hold. "
                "Cover distinct ways the requested condition can appear, "
                "including less frequent but directly relevant cues. When "
                "the task supports enough distinct evidence, propose exactly "
                f"{feature_budget} features. Prefer direct, precise evidence "
                "over broad correlates. Do not assume access to dataset "
                "examples, individual annotations, evaluation labels, or "
                "benchmark-specific knowledge. Do not invent demographic or "
                "contextual proxies that are not part of the task."
            ),
            CONSTRAINTS_ADDITIONAL="",
        )
