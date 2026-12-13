"""Answer-layer evaluation: one F1 core + three (df, gt_path) interfaces.

  eval_rowset         F1 core (set input, single-column engine GT file)
  eval_filter         F1 of an assembled answer table
  eval_argmax_choice  SemBench "most/least" binary caliber (Q3-family)
  eval_rel_err        scalar relative error (vendored SemBench S2)
  eval_group_rel_err  group-count relative error (vendored SemBench S3)

Aggregation scoring lives in workloads/core/sembench_eval.py (provenance
header + >>>/<<< verbatim regions); the checker is
revision/exp/R1.D3.1/4-sembench-reuse/_check_verbatim.py. Legacy
calibers (eval_scalar / eval_set) moved to their only consumers (the
_finalize* drivers, the animals scenario) on 2026-11-19.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from workloads.core.sembench_eval import (
    SEMBENCH_GENERIC,
    SEMBENCH_MOVIE,
)

INF = float("inf")


def eval_rowset(
    retrieved: set[tuple] | list[tuple],
    gt_path: Path | pd.DataFrame,
    selected_col: str,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Row-set F1 of a retrieved set against a single-column engine GT
    file. A limited answer must already have been cut to its first k rows.
    SemBench Movie Q1/Q2 use min(k, |GT|) for recall. Medical Q3/Q8 keep
    all hits and pad the reference to k with misses, equivalent for unique
    patient IDs. Never truncate the gold file to its first k rows.
    """
    source = (
        gt_path if isinstance(gt_path, pd.DataFrame) else pd.read_csv(gt_path)
    )
    gt = set(source[[selected_col]].itertuples(index=False, name=None))
    retrieved = {tuple(t) for t in retrieved}
    if limit is not None and len(retrieved) > limit:
        raise ValueError("Apply LIMIT before converting the answer to a set")
    tp = len(gt.intersection(retrieved))
    fp = len(retrieved - gt)
    target = len(gt) if limit is None else min(limit, len(gt))
    fn = target - tp
    if fp == 0 and fn == 0 and tp == 0:
        precision = 1.0
        recall = f1 = 1.0 if limit is None else 0.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
    return {
        "kind": "rowset",
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_gt": target,
        "n_retrieved": len(retrieved),
        "gt_empty": not gt,
    }


def eval_filter(
    answer: pd.DataFrame,
    gt_path: Path | pd.DataFrame,
    selected_col: str,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """F1 of an assembled answer table (engine GT file format)."""
    if limit is not None:
        answer = answer.head(limit).dropna(subset=[selected_col])
    retrieved = {tuple(row) for row in answer[[selected_col]].values}
    return eval_rowset(retrieved, gt_path, selected_col, limit=limit)


def eval_argmax_choice(
    answer: pd.DataFrame, gt_path: Path | pd.DataFrame, cols: list[str]
) -> dict[str, Any]:
    """SemBench "most/least" caliber: an exactly-one-row answer is fully
    correct iff its value tuple is one of the GT's tied extremes.

    Source: src/scenario/animals/evaluation/evaluate.py:75-93 (Q3/Q4)
    and :135-173 (Q10 pair variant), generalized from positional columns
    to named ``cols``; both sides str-coerced. Multi-row or empty
    answers score 0 against non-empty GT -- the NL's "ties are broken
    arbitrarily" prescribes a single-value answer format. Divergence vs
    source: a both-empty answer scores 1.0 here (the eval_rowset
    convention); SemBench leaves f1 at the dataclass default --
    unreachable while GT files carry at least one extreme.
    """
    if isinstance(gt_path, pd.DataFrame):
        # A prefix supplies the matching media, not the final census winners.
        counts = gt_path.groupby(cols).size()
        winners = counts[counts == counts.max()].reset_index()
    else:
        winners = pd.read_csv(gt_path, dtype=str)
    gt = {
        tuple(str(v) for v in row)
        for row in winners[cols]
        .dropna()
        .itertuples(index=False, name=None)
    }
    if len(answer) == 0:
        score = 1.0 if not gt else 0.0
        return {
            "kind": "argmax_choice",
            "precision": score,
            "recall": score,
            "f1": score,
            "choice": None,
            "n_gt": len(gt),
        }
    choice = tuple(str(v) for v in answer.iloc[0][cols])
    hit = len(answer) == 1 and choice in gt
    return {
        "kind": "argmax_choice",
        "precision": 1.0 if hit else 0.0,
        "recall": 1.0 if hit else 0.0,
        "f1": 1.0 if hit else 0.0,
        "choice": choice if len(answer) == 1 else None,
        "n_gt": len(gt),
    }


def eval_rel_err(answer: pd.DataFrame, gt_path: Path) -> dict[str, Any]:
    """Scalar relative error; scoring by vendored SemBench (region S2).

    quality = 1/(1+rel_err) is the aggregate_table_generator transform
    (1/(1+inf) -> 0.0); inf maps to None to keep JSON finite.
    """
    m = SEMBENCH_GENERIC._generic_aggregation_evaluation(
        answer, pd.read_csv(gt_path)
    )
    return {
        "kind": "rel_err",
        "gt_path": str(gt_path),
        "rel_err": None if m.relative_error == INF else m.relative_error,
        "quality": 1.0 / (1.0 + m.relative_error),
        "mape": (
            None
            if m.mean_absolute_percentage_error == INF
            else m.mean_absolute_percentage_error
        ),
        "abs_err": None if m.absolute_error == INF else m.absolute_error,
    }


def eval_group_rel_err(
    answer: pd.DataFrame, gt_path: Path, key_col: str, count_col: str
) -> dict[str, Any]:
    """Group-count relative error; scoring by vendored SemBench (region
    S3). Named columns adapt to SemBench's positional (key, count)
    convention; a missing column raises KeyError (config error)."""
    gt_df = pd.read_csv(gt_path)
    m = SEMBENCH_MOVIE._evaluate_sentiment_counts(
        answer[[key_col, count_col]], gt_df[[key_col, count_col]]
    )
    return {
        "kind": "group_rel_err",
        "gt_path": str(gt_path),
        "rel_err": None if m.relative_error == INF else m.relative_error,
        "quality": 1.0 / (1.0 + m.relative_error),
        "mape": (
            None
            if m.mean_absolute_percentage_error == INF
            else m.mean_absolute_percentage_error
        ),
        "abs_error": None if m.absolute_error == INF else m.absolute_error,
    }
