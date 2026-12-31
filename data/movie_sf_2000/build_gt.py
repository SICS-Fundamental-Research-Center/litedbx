#!/usr/bin/env python3
"""Per-tuple ground-truth builder for the movie dataset, scale 2000
(2026-12-31; the scale-2000 twin of data/movie/build_gt.py).

This directory is the one the engine loads (DATASET_PATH in
workloads/scenarios/movie/_common.py): data_full.csv and the rowset GT
of the five wired queries live here. The GT files are copies of the
verified rowsets of data/movie/ground_truth and are NEVER rewritten
while their content is correct; on a fresh checkout (2026-12-31) a
missing copy is INSTALLED from the official files and an existing one is
only verified. This script verifies that and regenerates ONLY on content
divergence:

  Q1.csv   engine rowset == official Q1.csv rowset
  Q2.csv   engine rowset == official Q2.csv rowset (14 taken_3
           positives; differs from the official file by one trailing
           newline only -- byte diff disclosed, content set-equal)
  Q3.csv / Q4.csv / Q8.csv   engine rowsets == official Q2 rowset
           (the three aggregate queries share Q2's SemCQ verbatim)

Self-checks against the UNTOUCHED officials (exit 1 on mismatch):
    the five rowset checks above
    len(Q2 rows)          == official Q3.csv positive_review_cnt
    len(Q2 rows) / 120    == official Q4.csv positivity_ratio
    120 - len, len        == official Q8.csv NEGATIVE/POSITIVE counts
    every GT reviewId is a row of this directory's data_full.csv
    the five files are byte-identical to their data/movie/ground_truth
    namesakes, when that full-scale copy is present

Out of scope (unwired queries; tracked user assets, untouched):
Q5/Q6/Q7 (pair-join tables), Q9/Q10.

Sources: files/movie/raw_results/ground_truth (official SemBench GT --
ground truth by definition, no census needed; the official Q2 rowset IS
the tuple-level GT). MOVIE_N = 120 (taken_3 sample size). Deterministic,
no LLM, no run outputs. Idempotent.

Usage: python3 data/movie_sf_2000/build_gt.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GT = HERE / "ground_truth"
OFFICIAL = HERE.parents[1] / "files/movie/raw_results/ground_truth"
FULL_SCALE = HERE.parent / "movie" / "ground_truth"
MOVIE_N = 120  # taken_3 sample size (Q4 ratio denominator, Q8 base)

fails = 0


def ids(path: Path, col: str = "reviewId") -> set[str]:
    return set(pd.read_csv(path, dtype=str)[col].dropna())


off_q1 = ids(OFFICIAL / "Q1.csv")
off_q2 = ids(OFFICIAL / "Q2.csv")
table = ids(HERE / "data_full.csv")

# --------------------------- fresh checkout: install the official copies
# The engine copies carry no final newline (the only byte difference to
# the official Q2 file, disclosed above); Q3/Q4/Q8 equal the Q2 copy.
GT.mkdir(exist_ok=True)
q2_engine = (OFFICIAL / "Q2.csv").read_bytes().rstrip(b"\n")
for name, data in [("Q1", (OFFICIAL / "Q1.csv").read_bytes()),
                   ("Q2", q2_engine), ("Q3", q2_engine),
                   ("Q4", q2_engine), ("Q8", q2_engine)]:
    if not (GT / f"{name}.csv").exists():
        (GT / f"{name}.csv").write_bytes(data)
        print(f"INSTALLED {name}.csv <- official"
              + ("" if name == "Q1" else " Q2 rowset (engine form)"))

# ------------------------------------------- engine rowsets vs officials
checks: list[tuple[str, bool, str]] = []
for name, official in [("Q1", off_q1), ("Q2", off_q2)]:
    mine = ids(GT / f"{name}.csv")
    ok = mine == official
    note = ""
    if ok and (GT / f"{name}.csv").read_bytes() != (
            OFFICIAL / f"{name}.csv").read_bytes():
        note = " (byte diff: trailing newline only, disclosed)"
    checks.append((f"{name}.csv engine set == official "
                   f"({len(official)} reviewIds)", ok, note))

# Q3/Q4/Q8 engine rowsets must equal the official Q2 rowset (shared SemCQ)
for name in ["Q3", "Q4", "Q8"]:
    mine = ids(GT / f"{name}.csv")
    ok = mine == off_q2
    if not ok:  # regenerate from the official rowset, never from a run
        (GT / f"{name}.csv").write_bytes(q2_engine)
        print(f"REGENERATED {name}.csv <- official Q2 rowset "
              f"(content had diverged)")
        ok = ids(GT / f"{name}.csv") == off_q2
    checks.append((f"{name}.csv engine set == official Q2 rowset", ok, ""))

# --------------------------- GT ids are rows of this scale's base table
for name in ["Q1", "Q2", "Q3", "Q4", "Q8"]:
    mine = ids(GT / f"{name}.csv")
    checks.append((f"{name}.csv reviewIds are rows of data_full.csv "
                   f"({len(mine)} ids)", mine <= table, ""))

# ---------- byte identity with the full-scale copy, when it is present
if FULL_SCALE.is_dir():
    for name in ["Q1", "Q2", "Q3", "Q4", "Q8"]:
        same = (GT / f"{name}.csv").read_bytes() == (
            FULL_SCALE / f"{name}.csv").read_bytes()
        checks.append((f"{name}.csv bytes == data/movie/ground_truth "
                       f"copy", same, ""))
else:
    print("SKIP  full-scale copy data/movie/ground_truth not present")

# --------------------------------------- aggregate anchors vs officials
n_pos = len(off_q2)
q3_off = int(pd.read_csv(OFFICIAL / "Q3.csv")["positive_review_cnt"].iloc[0])
q4_off = float(pd.read_csv(OFFICIAL / "Q4.csv")["positivity_ratio"].iloc[0])
q8_off = pd.read_csv(OFFICIAL / "Q8.csv")
q8_neg = int(q8_off.loc[q8_off.scoreSentiment == "NEGATIVE", "count"].iloc[0])
q8_pos = int(q8_off.loc[q8_off.scoreSentiment == "POSITIVE", "count"].iloc[0])
checks += [
    ("len(Q2 positives) == official Q3 count",
     n_pos == q3_off, f" mine={n_pos} official={q3_off}"),
    ("len/120 == official Q4 ratio",
     abs(n_pos / MOVIE_N - q4_off) < 1e-6,
     f" mine={n_pos / MOVIE_N:.8f} official={q4_off:.8f}"),
    ("120-len/len == official Q8 NEG/POS counts",
     (MOVIE_N - n_pos, n_pos) == (q8_neg, q8_pos),
     f" mine=({MOVIE_N - n_pos},{n_pos}) official=({q8_neg},{q8_pos})"),
]

for name, ok, extra in checks:
    fails += not ok
    print(f"{'EQUAL' if ok else 'DIFF '} {name}{extra}")
print(f"RESULT: {'ALL SELF-CHECKS EQUAL' if fails == 0 else f'{fails} FAILURES'}")
sys.exit(1 if fails else 0)
