#!/usr/bin/env python3
"""Base-table builder for the mmqa dataset (2026-12-31).

SemBench ships MMQA at full scale and cuts it to a scale factor with its
own generator (MMQADataGenerator, seed 42). The two 200-row universes of
this directory are two of its scale-200 outputs, unchanged:

    movie/data_full.csv    == sf_200/lizzy_caplan_text_data.csv
    airport/data_full.csv  == sf_200/tampa_international_airport.csv

The generator reads files/mmqa/source_data and writes files/mmqa/data/
sf_200; this repo keeps the unzipped SemBench archive in
files/mmqa/data/mmqa_data, so the generator runs on a temporary working
directory that links to it. Nothing is written under files/.

Needs the SemBench source tree (src/scenario/mmqa/preparation/
generate_data.py): set SEMBENCH_ROOT if it is not at ~/Workspace/SemBench.

Self-checks (exit 1 on mismatch): 200 rows and row_id 0..199 per table,
column lists, a table on disk == the generator output byte-wise (a
missing table is created on a fresh checkout). A table that holds the
same rows at other row_ids is reported as DISCLOSED and left untouched.

Usage: python3 data/mmqa/build_dataset.py
"""
from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / "files/mmqa/data/mmqa_data"  # the unzipped SemBench archive
SEMBENCH_GEN = Path(os.environ.get(
    "SEMBENCH_ROOT", Path.home() / "Workspace/SemBench")) / (
    "src/scenario/mmqa/preparation/generate_data.py")
SF = 200  # MMQA scale factor of the two universes

# universe -> (generator method, table it writes at this scale, columns)
TABLES = {
    "movie": ("_generate_lizzy_caplan_text_data_per_scale_factor",
              "lizzy_caplan_text_data.csv", ["row_id", "title", "url", "text"]),
    "airport": ("_generate_airport_text_data_per_scale_factor",
                "tampa_international_airport.csv",
                ["row_id", "Airlines", "Destinations", "Airport"]),
}

fails = 0

# ------------------------------------------------ run SemBench's generator
with tempfile.TemporaryDirectory(prefix="litedbx_mmqa_") as tmp:
    os.makedirs(os.path.join(tmp, "files/mmqa"))
    os.symlink(SOURCE, os.path.join(tmp, "files/mmqa/source_data"))
    spec = importlib.util.spec_from_file_location("mmqa_generate_data",
                                                  SEMBENCH_GEN)
    gen_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_module)
    gen = gen_module.MMQADataGenerator(tmp, SF, skip_download=True)
    built = {}
    for sub, (method, name, _) in TABLES.items():
        getattr(gen, method)()
        built[sub] = (Path(gen.output_data_dir) / name).read_bytes()


def rows(frame: pd.DataFrame) -> list[tuple]:
    return list(frame.drop(columns="row_id").itertuples(index=False,
                                                         name=None))


for sub, (method, name, columns) in TABLES.items():
    table = pd.read_csv(io.BytesIO(built[sub]), dtype=str, keep_default_na=False)
    CHECKS = [
        ("rows", len(table), SF),
        ("row_id is 0..n-1", table.row_id.astype(int).tolist(),
         list(range(SF))),
        ("columns", table.columns.tolist(), columns),
    ]
    for label, mine, want in CHECKS:
        ok = mine == want
        fails += not ok
        print(f"{'EQUAL' if ok else 'DIFF '} {sub} {label}"
              + ("" if ok else f": {mine}"))

    path = HERE / sub / "data_full.csv"
    cur = path.read_bytes() if path.exists() else None
    if cur is None:  # first build on a fresh checkout
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(built[sub])
        print(f"CREATED {sub}/data_full.csv ({len(table)} rows)")
    elif cur == built[sub]:
        print(f"EQUAL {sub}/data_full.csv bytes ({len(cur)} chars, no write)")
    else:
        cur_t = pd.read_csv(path, dtype=str, keep_default_na=False)
        if sorted(rows(cur_t)) == sorted(rows(table)):
            if cur_t.shape == table.shape:
                moved = cur_t.index[(cur_t.drop(columns="row_id")
                                     != table.drop(columns="row_id"))
                                    .any(axis=1)].tolist()
            else:
                moved = []
            print(f"DISCLOSED {sub}/data_full.csv: the same {len(table)} rows "
                  f"as the generator output, but {len(moved)} rows sit at "
                  f"other row_ids ({moved[:8]}); file left untouched")
        else:
            path.write_bytes(built[sub])
            print(f"REGENERATED {sub}/data_full.csv ({len(table)} rows)")
            fails += 1

print(f"RESULT: {'ALL SELF-CHECKS EQUAL' if fails == 0 else f'{fails} FAILURES'}")
sys.exit(1 if fails else 0)
