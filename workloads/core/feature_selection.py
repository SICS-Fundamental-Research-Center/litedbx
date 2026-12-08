"""Logical feature grouping and budget-aware selection."""

# The selector keeps grouping and ranking state together for readability.
# pylint: disable=too-many-locals

from collections import defaultdict
from dataclasses import dataclass

from data_structure import PopulationSpec

from .semantic_features import (
    BudgetFeatureKey,
    SemanticFeatureKey,
    budget_feature_key,
)


@dataclass(frozen=True)
class FeatureSelection:
    """Result of selecting logical features under one global budget."""

    features_by_query: dict[str, list[PopulationSpec]]
    ranked_feature_names: list[str]
    selected_feature_names: list[str]
    selected_keys: frozenset[BudgetFeatureKey]
    # Global-pooled mode only: each branch's relevance window into the
    # pooled ranking (subset of selected_feature_names, global order).
    windows_by_query: dict[str, list[str]] | None = None


def select_feature_groups(
    features_by_query: dict[str, list[PopulationSpec]],
    importance_by_query: dict[str, dict[str, float]],
    required_exact_keys: set[SemanticFeatureKey],
    budget: int,
) -> FeatureSelection:
    """Rank logical feature groups and retain at most ``budget`` groups.
    """
    if budget < 0:
        raise ValueError("External feature budget cannot be negative.")
    if features_by_query.keys() != importance_by_query.keys():
        raise ValueError("Feature spaces and importance tables must align.")

    specs_by_key: dict[BudgetFeatureKey, list[PopulationSpec]] = {}
    importance_by_key: defaultdict[BudgetFeatureKey, float] = defaultdict(float)
    for q_name, feature_space in features_by_query.items():
        for spec in feature_space:
            key = budget_feature_key(spec, required_exact_keys)
            specs_by_key.setdefault(key, []).append(spec)
            importance_by_key[key] += importance_by_query[q_name].get(
                spec.target_col, 0.0
            )

    ranked_keys = sorted(
        specs_by_key, key=importance_by_key.__getitem__, reverse=True
    )
    selected_keys = frozenset(ranked_keys[:budget])

    ranked_feature_names = _feature_names(ranked_keys, specs_by_key)
    selected_feature_names = _feature_names(
        [key for key in ranked_keys if key in selected_keys], specs_by_key
    )
    selected_features = {
        q_name: [
            spec
            for spec in feature_space
            if budget_feature_key(spec, required_exact_keys) in selected_keys
        ]
        for q_name, feature_space in features_by_query.items()
    }
    return FeatureSelection(
        features_by_query=selected_features,
        ranked_feature_names=ranked_feature_names,
        selected_feature_names=selected_feature_names,
        selected_keys=selected_keys,
    )


def select_feature_groups_per_branch(
    features_by_query: dict[str, list[PopulationSpec]],
    importance_by_query: dict[str, dict[str, float]],
    required_exact_keys: set[SemanticFeatureKey],
    budget: int,
) -> FeatureSelection:
    """Per-branch budgeted selection (user order 2026-11-29): every branch
    (= workload query) spends its OWN ``budget`` seats on its OWN top keys,
    ranked by that branch's importance alone — no cross-branch sum, no
    global seat competition. Branches are independent queries.

    Alias handling within a branch: a logical key with several materialized
    aliases contributes ``max`` alias importance (summing aliases of the
    same logical feature would double-count). The returned
    ``selected_keys``/``selected_feature_names`` are the union across
    branches (deployment accounting); ``features_by_query`` keeps each
    branch's own selection only.
    """
    if budget < 0:
        raise ValueError("External feature budget cannot be negative.")
    if features_by_query.keys() != importance_by_query.keys():
        raise ValueError("Feature spaces and importance tables must align.")

    specs_by_query: dict[str, dict[BudgetFeatureKey, list[PopulationSpec]]] = {}
    importance_by_branch: dict[str, dict[BudgetFeatureKey, float]] = {}
    for q_name, feature_space in features_by_query.items():
        by_key: dict[BudgetFeatureKey, list[PopulationSpec]] = {}
        imp: dict[BudgetFeatureKey, float] = {}
        for spec in feature_space:
            key = budget_feature_key(spec, required_exact_keys)
            by_key.setdefault(key, []).append(spec)
            imp[key] = max(imp.get(key, 0.0),
                           importance_by_query[q_name].get(spec.target_col, 0.0))
        specs_by_query[q_name] = by_key
        importance_by_branch[q_name] = imp

    selected_keys_by_query: dict[str, frozenset[BudgetFeatureKey]] = {}
    for q_name, imp in importance_by_branch.items():
        ranked = sorted(imp, key=imp.__getitem__, reverse=True)
        selected_keys_by_query[q_name] = frozenset(ranked[:budget])

    selected_features = {
        q_name: [
            spec
            for spec in feature_space
            if budget_feature_key(spec, required_exact_keys)
            in selected_keys_by_query[q_name]
        ]
        for q_name, feature_space in features_by_query.items()
    }

    union_keys = set().union(*selected_keys_by_query.values())
    ranked_feature_names: list[str] = []
    for q_name, imp in importance_by_branch.items():
        ranked = sorted(imp, key=imp.__getitem__, reverse=True)
        ranked_feature_names += _feature_names(
            ranked, specs_by_query[q_name]
        )
    ranked_feature_names = list(dict.fromkeys(ranked_feature_names))
    selected_names_by_query = {
        q_name: _feature_names(
            sorted(imp, key=imp.__getitem__, reverse=True)[:budget],
            specs_by_query[q_name],
        )
        for q_name, imp in importance_by_branch.items()
    }
    selected_feature_names = list(
        dict.fromkeys(
            name
            for q_name in selected_names_by_query
            for name in selected_names_by_query[q_name]
        )
    )
    return FeatureSelection(
        features_by_query=selected_features,
        ranked_feature_names=ranked_feature_names,
        selected_feature_names=selected_feature_names,
        selected_keys=frozenset(union_keys),
    )


def select_feature_groups_global_pooled(
    features_by_query: dict[str, list[PopulationSpec]],
    importance_by_query: dict[str, dict[str, float]],
    required_exact_keys: set[SemanticFeatureKey],
    pool_budget: int,
    per_query_budget: int,
) -> FeatureSelection:
    """Global pooled selection (user order 2026-12-02): one workload-wide
    ranking under a pooled trim budget of ``b_se * n_branches``, then each
    branch keeps a relevance window into that pooled ranking.

    - Ranking: per-branch alias importances collapse to ``max`` (summing
      aliases of one logical feature would double-count), are normalized
      by the branch's own maximum, then averaged over ALL branches —
      branches that never see a key contribute zero (response-for-review:
      "averages the normalized attribute importance scores across queries").
    - Pool: the top ``pool_budget`` logical keys survive the trim; this is
      the shared budget each branch contributes ``b_se`` seats to, so the
      shared build keeps the selection freedom of per-query builds.
    - Window: each branch sees pool keys whose normalized importance is
      positive on that branch, in global ranking order; a branch whose
      window would be empty falls back to its own required predicate keys.
      Rewrite enumeration stays within the window, capped at
      ``per_query_budget`` prefixes.
    """
    if pool_budget < 0 or per_query_budget < 0:
        raise ValueError("Selection budgets cannot be negative.")
    if features_by_query.keys() != importance_by_query.keys():
        raise ValueError("Feature spaces and importance tables must align.")

    specs_by_key: dict[BudgetFeatureKey, list[PopulationSpec]] = {}
    normalized_by_query: dict[str, dict[BudgetFeatureKey, float]] = {}
    for q_name, feature_space in features_by_query.items():
        raw: dict[BudgetFeatureKey, float] = {}
        for spec in feature_space:
            key = budget_feature_key(spec, required_exact_keys)
            specs_by_key.setdefault(key, []).append(spec)
            raw[key] = max(
                raw.get(key, 0.0),
                importance_by_query[q_name].get(spec.target_col, 0.0),
            )
        branch_max = max(raw.values(), default=0.0)
        if branch_max > 0:
            normalized_by_query[q_name] = {
                key: value / branch_max for key, value in raw.items()
            }
        else:
            normalized_by_query[q_name] = dict.fromkeys(raw, 0.0)

    branches = list(features_by_query)
    global_score: dict[BudgetFeatureKey, float] = {
        key: sum(
            normalized_by_query[q_name].get(key, 0.0)
            for q_name in branches
        )
        / len(branches)
        for key in specs_by_key
    }
    ranked_keys = sorted(specs_by_key, key=global_score.__getitem__,
                         reverse=True)
    pool_keys = ranked_keys[:pool_budget]
    pool_key_set = set(pool_keys)

    windows_by_query: dict[str, list[str]] = {}
    selected_features: dict[str, list[PopulationSpec]] = {}
    for q_name in branches:
        normalized = normalized_by_query[q_name]
        window_keys = [
            key for key in pool_keys if normalized.get(key, 0.0) > 0.0
        ]
        if not window_keys:
            window_keys = [
                key
                for key, specs in specs_by_key.items()
                if key[0] == "semantic"
                and any(spec in features_by_query[q_name] for spec in specs)
            ]
        windows_by_query[q_name] = _feature_names(window_keys, specs_by_key)
        window_key_set = set(window_keys)
        selected_features[q_name] = [
            spec
            for spec in features_by_query[q_name]
            if budget_feature_key(spec, required_exact_keys) in window_key_set
        ]

    return FeatureSelection(
        features_by_query=selected_features,
        ranked_feature_names=_feature_names(ranked_keys, specs_by_key),
        selected_feature_names=_feature_names(pool_keys, specs_by_key),
        selected_keys=frozenset(pool_key_set),
        windows_by_query=windows_by_query,
    )


def _feature_names(
    keys: list[BudgetFeatureKey],
    specs_by_key: dict[BudgetFeatureKey, list[PopulationSpec]],
) -> list[str]:
    """Flatten aliases while preserving logical ranking order."""
    return list(
        dict.fromkeys(
            spec.target_col for key in keys for spec in specs_by_key[key]
        )
    )
