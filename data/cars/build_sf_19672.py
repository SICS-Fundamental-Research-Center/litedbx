#!/usr/bin/env python3
"""Scale-factor builder for the cars dataset (2026-12-31).

SemBench ships the cars tables at the full scale (157,376 cars) and its
official ground truth at the scale factor 19,672 (the no-suffix files of
files/cars/raw_results/ground_truth). This script cuts the full tables
down to that scale with SemBench's own sampler, so the two builders of
this directory have their source without any hand-made table:

    files/cars/data/full_data/*.csv
      --SemBench scale_down_data(seed 42)-->  files/cars/data/sf_19672/
          car_data.csv, image_data.csv, audio_data.csv,
          text_complaints_data.csv, car_data_denormalized.csv
      --> build_dataset.py --> data_full.csv
      --> build_gt.py      --> ground_truth/

It is the kept form of step 1-2 of
revision/exp/R1.D3.1/2-batch-run/_phase0_cars_19672.py (2026-11-18),
which produced the tables in use. scale_down_data is a pure function of
the full tables and the seed; the parity of the result with the official
ground truth is checked by build_gt.py.

Needs the SemBench source tree (src/scenario/cars/preparation/
generate_data.py): set SEMBENCH_ROOT if it is not at ~/Workspace/SemBench.

Self-checks (exit 1 on mismatch): table sizes 19,672 / 3,765 / 175 /
19,657; the denormalized subset has one row per car and exactly 19,672
rows; each written table == the table already on disk, byte-wise (a
missing table is created; a drifted table is rewritten and reported).

Usage: python3 data/cars/build_sf_19672.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FULL = REPO / "files/cars/data/full_data"
SF_DIR = REPO / "files/cars/data/sf_19672"
SEMBENCH_GEN = Path(os.environ.get(
    "SEMBENCH_ROOT", Path.home() / "Workspace/SemBench")) / (
    "src/scenario/cars/preparation/generate_data.py")
SF = 19672  # official cars scale factor
SEED = 42

fails = 0

spec = importlib.util.spec_from_file_location("cars_generate_data",
                                              SEMBENCH_GEN)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

# ------------------------------------------------- SemBench scale-down
car_t = pd.read_csv(FULL / "car_data_full.csv", dtype={"car_id": str, "vin": str})
img_t = pd.read_csv(FULL / "image_data_full.csv", dtype=str)
aud_t = pd.read_csv(FULL / "audio_data_full.csv", dtype=str)
cmp_t = pd.read_csv(FULL / "text_complaints_data_full.csv", dtype=str)
car_sf, img_sf, aud_sf, cmp_sf = gen.scale_down_data(
    car_table=car_t, image_table=img_t, audio_table=aud_t,
    complaints_table=cmp_t, scaling_factor=SF, seed=SEED,
)

# ------------------------------------------- denormalized subset (1 row / car)
denorm = pd.read_csv(
    FULL / "car_data_denormalized.csv",
    dtype={"car_id": str, "vin": str, "complaint_id": str,
           "image_id": str, "audio_id": str},
)
denorm_sf = denorm[denorm.car_id.isin(set(car_sf["car_id"]))] \
    .reset_index(drop=True)

TABLES = {
    "car_data.csv": car_sf,
    "image_data.csv": img_sf[["image_path", "image_id", "car_id"]],
    "audio_data.csv": aud_sf[["audio_path", "audio_id", "car_id"]],
    "text_complaints_data.csv": cmp_sf[["summary", "complaint_id", "car_id"]],
    "car_data_denormalized.csv": denorm_sf,
}

# ---------------------------------------------------------- self-checks
CHECKS = [
    ("cars", len(car_sf), SF),
    ("images", len(img_sf), 3765),
    ("audio", len(aud_sf), 175),
    ("complaints", len(cmp_sf), 19657),
    ("denormalized rows", len(denorm_sf), SF),
    ("denormalized is one row per car", denorm_sf.car_id.nunique(), SF),
    ("sampled cars are unique", car_sf["car_id"].nunique(), SF),
]
for name, mine, want in CHECKS:
    ok = mine == want
    fails += not ok
    print(f"{'EQUAL' if ok else 'DIFF '} {name}: {mine}")

# --------------------------------------------- write on drift only
SF_DIR.mkdir(parents=True, exist_ok=True)
for name, table in TABLES.items():
    path = SF_DIR / name
    new_csv = table.to_csv(index=False)
    cur = path.read_text() if path.exists() else None
    if cur is None:  # first build on a fresh checkout: nothing to compare with
        path.write_text(new_csv)
        print(f"CREATED {name} ({len(table)} rows)")
    elif cur != new_csv:
        path.write_text(new_csv)
        print(f"REGENERATED {name} ({len(table)} rows)")
        fails += 1
    else:
        print(f"EQUAL {name} bytes ({len(new_csv)} chars, no write)")

print(f"RESULT: {'ALL SELF-CHECKS EQUAL' if fails == 0 else f'{fails} FAILURES'}")
sys.exit(1 if fails else 0)
