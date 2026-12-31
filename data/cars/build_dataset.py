#!/usr/bin/env python3
"""Base-table builder for the cars dataset (2026-12-31).

Backfills the builder of data_full.csv, which had none: the table was
first written on 2026-11-18 for the R1.D3.1 universe and that script was
not kept. The engine table is the native-column projection of the
join-checked one-row-per-car table of the official sf_19672 scale -- the
same source build_gt.py takes its census from:

    files/cars/data/sf_19672/car_data_denormalized.csv
      -> data_full.csv  19,672 rows; columns = the roles of config.yaml in
                         the order id (car_id, vin), base (fuel_type,
                         transmission, year), foreign keys (summary,
                         image_path, audio_path)

build_sf_19672.py of this directory makes the sf_19672 tables from the
full SemBench tables; run it first on a fresh checkout.

The judgment columns of the source (damage_status, detailed_problem,
generic_problem, crash, fire, component_class, numberOfInjuries, ...)
never enter the table: they are GT-side and the engine must not see them.
Media paths are repo-relative (files/cars/data/...), so the table does not
depend on where the repository is checked out.

Self-checks (exit 1 on mismatch): row count; car_id and vin uniqueness;
no judgment column leaked; every column equals the source column; path
counts; every non-empty path is repo-relative and exists on disk; rebuilt
table == current file byte-wise (the file is rewritten only on drift,
never from a run; a missing file is created on a fresh checkout).

Usage: python3 data/cars/build_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DENORM = REPO / "files/cars/data/sf_19672/car_data_denormalized.csv"
CARS_N = 19672  # official sf_19672 scale

cfg = yaml.safe_load((HERE / "config.yaml").read_text())
COLUMNS = cfg["id_features"] + cfg["base_features"] + cfg["foreign_keys"]
# GT-side judgment columns of the source: they must never reach the table
JUDGMENT = {"damage_status", "detailed_problem", "generic_problem", "crash",
            "fire", "component_class", "numberOfInjuries"}

fails = 0

d = pd.read_csv(DENORM, dtype=str, keep_default_na=False)
cars = d[COLUMNS]

# ---------------------------------------------------------- self-checks
paths = [p for c in ("image_path", "audio_path") for p in cars[c] if p]
missing = [p for p in paths if not (REPO / p).exists()]
CHECKS = [
    ("source rows", len(d), CARS_N),
    ("rows", len(cars), CARS_N),
    ("unique car_id", cars.car_id.nunique(), len(cars)),
    ("unique vin", cars.vin.nunique(), len(cars)),
    ("source carries the judgment columns (leak check is meaningful)",
     JUDGMENT <= set(d.columns), True),
    ("no judgment column in the table",
     not (set(cars.columns) & JUDGMENT), True),
    ("every column equals the source column",
     all(cars[c].tolist() == d[c].tolist() for c in COLUMNS), True),
    ("image paths", int((cars.image_path != "").sum()), 3765),
    ("audio paths", int((cars.audio_path != "").sum()), 175),
    ("paths are repo-relative",
     all(p.startswith("files/cars/data/") for p in paths), True),
]
for name, mine, want in CHECKS:
    ok = mine == want
    fails += not ok
    print(f"{'EQUAL' if ok else 'DIFF '} {name}: {mine}")
fails += bool(missing)
print(f"{'EQUAL' if not missing else 'DIFF '} media files exist on disk"
      + ("" if not missing else f": {missing[:3]} ({len(missing)} missing)")
      + f" ({len(paths)} paths)")

# --------------------------------------------- regenerate on drift only
cur_path = HERE / "data_full.csv"
new_csv = cars.to_csv(index=False)
cur = cur_path.read_text() if cur_path.exists() else None
if cur is None:  # first build on a fresh checkout: nothing to compare with
    cur_path.write_text(new_csv)
    print(f"CREATED data_full.csv ({len(cars)} rows)")
elif cur != new_csv:
    cur_path.write_text(new_csv)
    print(f"REGENERATED data_full.csv ({len(cars)} rows)")
    fails += 1
else:
    print(f"EQUAL data_full.csv bytes ({len(new_csv)} chars, no write)")

print(f"RESULT: {'ALL SELF-CHECKS EQUAL' if fails == 0 else f'{fails} FAILURES'}")
sys.exit(1 if fails else 0)
