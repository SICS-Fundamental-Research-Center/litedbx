"""Logical feature grouping and budget-aware selection."""

# The selector keeps grouping and ranking state together for readability.
# pylint: disable=too-many-locals

from dataclasses import dataclass

from data_structure import PopulationSpec

# User order 2026-12-27: a branch's relevance window into the pooled ranking is capped at its
# per-query budget.  The rewrite trains one forest per prefix of the window, so every window
# attribute is materialised on the branch's Sigma frame; but the deployed candidate must have
# its active features inside the first ``per_query_budget`` window entries (caliber-A feasible
# set, query_execution._caliber_a_indices), so prefixes beyond that cap can never be deployed
# and their materialisation / training is pure waste (Movie 12-27: Q1's 1,865-row frame paid for
# 9 attributes where 5 are deployable).  Set to False to restore the full positivity window.
POOL_WINDOW_CAP_TO_BUDGET = True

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
    # Each branch's relevance window into the pooled ranking (subset
    # of selected_feature_names, global order).
    windows_by_query: dict[str, list[str]]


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
        if POOL_WINDOW_CAP_TO_BUDGET and len(window_keys) > per_query_budget:
            # prefixes beyond the per-query budget are never deployable (see module note)
            window_keys = window_keys[:per_query_budget]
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
