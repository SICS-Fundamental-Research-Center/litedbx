"""Shared paths and helpers for the medical scenario queries."""
from pathlib import Path

from data_structure import SemCQ, SemUCQ
from workloads.core.answer_eval import eval_filter
from workloads.core.ucq_exec import single

REPO = Path(__file__).resolve().parents[3]
CURRENT_DIR = REPO / "workloads"  # config.yaml lives here
DATASET_PATH = REPO / "data/medical"
# Ground truth, two layers side by side (11-18 consolidation): bare-name
# files are engine-layer rowsets (per-branch / composed); ``Q*_answer.csv``
# are the aggregate answer GTs used by the official-answer evaluators.
GT_DIR = DATASET_PATH / "ground_truth"


def self_ucq(name: str, cq: SemCQ, gt: Path) -> SemUCQ:
    """Apply patient limits only at final answer assembly and scoring."""
    limit = {"Q3": 5, "Q8": 100}.get(name)
    return SemUCQ(
        queries={name: cq},
        gt_path=gt,
        assembler=(
            single(name) if limit is None else lambda t: t[name].head(limit)
        ),
        evaluator=lambda a, p: eval_filter(a, p, cq.selected[0], limit=limit),
    )
