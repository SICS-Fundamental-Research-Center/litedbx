# LiteDBX

This is the repository for the code and [full-version paper](litedbx_full.pdf) of LiteDBX.

LiteDBX is a lightweight query engine for multi-modal data with LLM-based feature extraction and query translation, with provable error certificates.

## Features

- **Semantic Query Processing**: run semantic queries (SemCQ) over text, image, and structured data
- **Coreset Construction**: label-efficient sampling with k-NN coreset expansion
- **Feature Space Generation & Refinement**: LLM-driven attribute extraction with feedback loops
- **Label Propagation**: classifier-based semi-supervised propagation to unlabeled data
- **Query Translation**: semantic predicates → interpretable bounded-UCQ rules
- **Error Certificates**: objective and subjective bounds on translation quality, including dynamic σ-pool certificates under data updates (with carryover for drained streams)
- **Incremental Maintenance**: selective refresh — reuse or refresh per query, guided by the certificate
- **Dynamic Data Streams**: update-stream execution and drifted-query reuse (`query_drift.py`)

## Setup

### Prerequisites

- Python 3.12+ and [uv](https://github.com/astral-sh/uv)
- [vLLM](https://github.com/vllm-project/vllm) (separate environment) for local model hosting

### Hardware

Local models are hosted with vLLM on 4× NVIDIA GeForce RTX 3090 (24 GiB each). Each modality has a dedicated front: text queries are served by `qwen3-30b-fp8` (:8004), image queries by `qwen3-vl-30b` (:8005), and audio queries by `qwen3-omni` (:8008 bf16 / :8009 AWQ).

### Installation

```bash
# Main environment (does not include vLLM)
uv sync && source .venv/bin/activate

# Dedicated vLLM environment (servem.sh activates it automatically)
python -m venv ~/venv/vllm
source ~/venv/vllm/bin/activate && pip install vllm
```

### Environment Configuration

```bash
mv .env.example .env   # then fill in your keys
```

| Variable                                       | Purpose                      |
| ---------------------------------------------- | ---------------------------- |
| `BLSC_API_KEY` / `BLSC_ENDPOINT`           | BLSC gateway (remote models) |
| `DASHSCOPE_API_KEY` / `DASHSCOPE_ENDPOINT` | DashScope (remote models)    |

## Serving Local Models

```bash
./servem.sh                     # list preconfigured models
./servem.sh start qwen3-30b-fp8 # serve a model (tmux); API at http://localhost:<PORT>/v1
./servem.sh stop qwen3-30b-fp8  # stop the session and clear state
./servem.sh status [MODEL]      # show session status
./servem.sh help                # full instructions
```

| Model                  | Type         | Default Port | GPUs | Max Length |
| ---------------------- | ------------ | ------------ | ---- | ---------- |
| `llama3-8b`          | Text         | 8000         | 0    | 8192       |
| `qwen3-4b`           | Text         | 8001         | 1    | 32768      |
| `qwen3-30b-fp8`      | Text         | 8004         | 0,1  | 32768      |
| `qwen3-vl-2b`        | Vision       | 8006         | 2,3  | 32768      |
| `qwen3-vl-4b`        | Vision       | 8007         | 2,3  | 32768      |
| `qwen3-vl-8b`        | Vision       | 8002         | 2,3  | 32768      |
| `llava-v1.6-7b`      | Vision       | 8003         | 2,3  | 32768      |
| `qwen3-vl-30b`       | Vision       | 8005         | 2,3  | 32768      |
| `qwen3-omni-30b`     | Omni (T+V+A) | 8008         | 0-3  | 32768      |
| `qwen3-omni-30b-awq` | Omni (T+V+A) | 8009         | 2,3  | 32768      |

Tensor parallelism is enabled automatically for multi-GPU models; GPU memory utilization is configured per model and ports auto-increment if busy. To add models, edit the configuration arrays at the top of [`servem.sh`](servem.sh).

## Data Setup

Two directories are involved:

- **`files/`** — the raw [SemBench](https://sembench.ngrok.io/) material: source tables, media, query specs and official ground truth. It is not tracked; download it from SemBench and unpack it at the repo root (`files/animals`, `files/cars`, …). The cars builder also calls SemBench's own sampler, so it needs the SemBench source tree.
- **`data/`** — the engine datasets the workloads load. Git tracks the build scripts, each `config.yaml`, and three small base tables (medical; the two of mmqa). Ground truth is never tracked: the `build_gt.py` of each dataset builds all of it from `files/`. Everything else is built from `files/` as well:

```
data/
├── animals/          # Wildlife, scale 200
├── cars/             # scale 19,672
├── ecomm_sf_2000/    # E-Commerce, 2,000 products
├── medical/          # 11,112 patients
├── mmqa/             # movie/ and airport/ universes, 200 rows each
└── movie_sf_2000/    # Movie, scale 2000
```

### Building a dataset and its ground truth

Each dataset directory carries the same two scripts. Both are deterministic, need no model or network, and are idempotent: on an already-built dataset they write nothing and end with `RESULT: ALL SELF-CHECKS EQUAL` (exit code 0).

```bash
python data/<dataset>/build_dataset.py   # base table  -> data_full.csv
python data/<dataset>/build_gt.py        # ground truth -> ground_truth/
```

| Script               | Builds            | What it checks                                                                                                                                                                                             |
| -------------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_dataset.py` | `data_full.csv` | row counts, unique ids, no label column leaks into the table, media paths exist on disk; an existing table that differs from the rebuild is rewritten and reported                                         |
| `build_gt.py`      | `ground_truth/` | tuple-level rowsets recomputed from the source labels; the official answer files are byte-copies from `files/<dataset>/raw_results/…` (installed when missing, never regenerated) and are hash-verified |

| Dataset           | Steps                                                        | Notes                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `animals`       | `build_dataset.py`, `build_gt.py`                        | one row per media item; species labels stay out of the base table                                                                                                                                                                                                                                                                                                                                                             |
| `cars`          | `build_sf_19672.py`, `build_dataset.py`, `build_gt.py` | SemBench ships cars at full scale only; `build_sf_19672.py` cuts it to the official scale factor 19,672 with SemBench's `scale_down_data` (seed 42). Set `SEMBENCH_ROOT` if SemBench is not at `~/Workspace/SemBench`. `ground_truth/Q2.csv` is the regenerated answer (`98676`), adopted 2026-12-29                                                                                                              |
| `ecomm_sf_2000` | `build_dataset.py`, `build_gt.py`                        | 2,000-row sample (seed 42); the ground truth is the official `ground_truth` SQL evaluated on the source table                                                                                                                                                                                                                                                                                                               |
| `medical`       | `build_dataset.py`, `build_gt.py`                        | the base table is tracked; the official `Q1`–`Q10` answer files are installed from `files/medical/raw_results/ground_truth`, the branch rowsets are generated                                                                                                                                                                                                                                                          |
| `mmqa`          | `build_dataset.py`, `build_gt.py`                        | two 200-row universes, both SemBench scale-200 outputs (`lizzy_caplan_text_data`, `tampa_international_airport`). Both tables are tracked; `build_dataset.py` rebuilds them with SemBench's generator (needs the SemBench source tree, like `cars`) and verifies them. The generator places two rows of `airport/data_full.csv` at other `row_id`s (136 and 154) than the tracked table, which the script reports |
| `movie_sf_2000` | `build_dataset.py`, `build_gt.py`                        | the aggregate answers of Q3/Q4/Q8 are read from `files/movie/raw_results/ground_truth/`                                                                                                                                                                                                                                                                                                                                     |

Two things to know when rebuilding elsewhere:

- `image_path` of `ecomm_sf_2000` and `audio_path` of `medical` are absolute paths built from the location of the script, so a rebuild under a different path produces that path (and the rebuilt medical table then differs from the tracked one).
- A fresh clone plus the SemBench `files/` rebuilds all six datasets byte-for-byte (checked 2026-12-31). `data/movie/` is the full 1.54M sync and is not used by the engine.

## Usage

### CLI (experiment harness)

```bash
uv run main.py --ls-configs                        # list experiment configs
uv run main.py --config configs/default.yaml       # run a config (repeat --config for several)
uv run main.py --config <cfg> --cold --certificate # no cache reads/writes + error certificates
```

Configs live under `exp/` as `<group>/<file>.yaml` task lists: each task names models, a `config_override` block (task-level knobs; the global `workloads/config.yaml` is shared live state), and workload/query objects — see `exp/configs/default.yaml`. Experiment directories under `exp/` are self-documenting: each carries its spec (`*_experiment.md`) and a script-generated `_summary.md`.

### Benchmarking Static and Dynamic Queries

`static_query.sh` and `dynamic_query.sh` run LiteDBX query by query and print the F1 of every query. They are the quickest way to check an installation and to try the two settings of the paper on your own machine:

```bash
./static_query.sh --lite    # full data, one build per query
./dynamic_query.sh --lite   # build on 60% of the data, then update to 80% and to 100%: reuse or refresh
```

Start with `--lite`. It runs the nine text-only queries (Movie Q1/Q2, E-Comm. Q1, MMQA Q1-Q5, Medical Q1) and needs the text model only. `--full` runs all 31 retrieval queries and additionally needs the vision and the audio model. The first run of a query is a cold build (the LLM proposes the attributes and extracts the features); a repeated run reuses the checkpoints under `.data_ckpt/query_bench_*` and every `feature_store*` directory, so no feature is extracted twice. Pass `--cold` for a fresh build.

**Choosing the queries.** `query_bench/bench.py --list-queries` prints the datasets, their queries and the modality each one needs. Restrict a run to some datasets or queries with `--datasets` and `--queries`:

```bash
./static_query.sh --full --datasets movie,mmqa
./dynamic_query.sh --full --queries movie:Q1,medical:Q6,cars:Q3
./static_query.sh --lite --gpus 2,3 --tag _rerun
```

`--queries` takes `dataset:query` pairs with the names from `--list-queries`. `--gpus` selects the GPU pool for the local models. `--tag` keeps this run's checkpoints apart from earlier ones, which gives a second, independent build of the same queries. Every run writes a CSV and the engine log to `exp/results/query_bench/`. `query_bench/bench.py --help` lists the remaining options.

### Python API

```python
import asyncio, logging
from workloads.scenarios import medical
from ldb_engine import LdbEngine

logging.basicConfig(level=logging.INFO)

workload = medical.get_workload(queries=["Q1"])   # loads workloads/config.yaml
asyncio.run(LdbEngine(workload).execute(debug=True))
```

### Execution Phases

1. **Preprocessing (Phase 1)** — static filters (Σ) retrieve sigma-satisfied data
2. **Coreset Construction (Phase 2)** — seed with human labels, materialize features for unlabeled data, expand the coreset via k-NN selection
3. **Schema Selection & Query Translation (Phase 3)** — rank and trim the feature space under the selection budget, then rewrite the semantic predicate into rules

## Configuration

Global defaults in [`workloads/config.yaml`](workloads/config.yaml):

```yaml
random_seed: 42
b_lab: 20            # human labels acquired initially
b_se: 5              # external feature selection budget
b_rew: 5             # query rewriting (disjunction) budget
b_fs: 10             # feature space generation budget
k_neighbors: 5       # neighbors for coreset expansion
loo_step: 1          # leave-one-out validation step
delta: 0.2           # bounds hold with probability ≥ 1 − delta
dynamic_setting: [1.0]  # dynamic update plan (growth fractions)
```

Feature toggles (all `True` by default): `enable_hitl`, `enable_conf_struct`, `enable_conf_pred`, `enable_enrich`, `enable_rewrite`, `enable_subj`, `enable_obj`, `enable_coreset_expansion`.

An evolving workload (`dynamic_setting` with several fractions) is always certified on its first partition. Its later steps accept optional keys: `eta` (a rewrite is refreshed when its certified error bound grows by more than this; default 0.6), `refresh_labels` (`draw` or `reuse`: whether a refresh may acquire new labels; default `draw`), `b_lab_refresh` (label budget of a refresh; default `b_lab`) and `refresh_champion_gate` (publish a refreshed rewrite only when it beats the incumbent on the labelled rows; default off).

Experiments override these per task via `config_override` in the experiment config — never by editing the global file.

### Defining a Workload

Each dataset is a module in `workloads/scenarios/`:

```python
from data_structure import Predicate, SemPredicate, SemCQ

Q1 = SemCQ(
    selected=["patient_id"],
    Sigma=[Predicate("symptoms", "!=", "")],       # static filter
    Ps=[SemPredicate(
        field="symptoms", modality="Text",
        succ_cond="The patient has an allergy",
        prompt="... judge whether the symptoms indicate an allergy ...",
    )],
)
SEM_QUERIES = {"Q1": Q1}

def get_workload(queries, config=None): ...        # -> LdbWorkload
```

## Project Structure

```
litedbx/
├── main.py                     # CLI entrance (experiment configs)
├── ldb_engine.py               # engine orchestration
├── query_drift.py              # reuse-aware execution of drifted query sequences
├── servem.sh                   # vLLM model serving
├── static_query.sh, dynamic_query.sh   # per-query benchmarks (see Benchmarking)
├── query_bench/                # their runner
├── workloads/
│   ├── config.yaml             # global configuration (live shared state)
│   ├── config_schema.py        # config validation
│   ├── ldb_workload.py         # engine-facing workload facade
│   ├── registry.py             # workload registry
│   ├── utils.py                # encoding, classifiers, rules, losses
│   ├── core/                   # feature_pipeline, semantic_features, feature_selection,
│   │                           # rewrite_candidates, coreset_maintainer,
│   │                           # query_execution (rewrite, errors, incremental), preprocessing, reporting
│   └── scenarios/              # one package per dataset: movie, animals, ecomm, medical, mmqa, cars
├── data_structure/             # sem_query, ldb_data(_manager), coreset, data_stream,
│                               # sigma_satisfied_data, annotation_sampling, llm_resp_templates
├── llm/                        # config.yaml (remote/local model routing), ldb_llm_client, prompts
├── exp/                        # experiment campaigns: <NN>_<name>/ specs, configs, results, _summary.md
├── paper/                      # paper sources (main + appendix)
├── data/                       # datasets (see Data Setup)
└── litedbx_full.pdf            # paper with appendix
```

## Experimental Setup

### Models

| Regime           | Text                                        | Vision                                    | Audio                                           |
| ---------------- | ------------------------------------------- | ----------------------------------------- | ----------------------------------------------- |
| Remote (gateway) | `Qwen3.6-Plus`                            | `Qwen3.6-Plus`                          | `Qwen3.8-Omni-Flash`                          |
| Local (vLLM)     | `Qwen3-30B-A3B-Instruct-2507-FP8` (:8004) | `Qwen3-VL-30B-A3B-Instruct-FP8` (:8005) | `Qwen3-Omni-30B-A3B` (:8008 bf16 / :8009 AWQ) |

Routing is configured in [`llm/config.yaml`](llm/config.yaml): every modality
is served by its dedicated front — text :8004, vision :8005, audio omni
:8008/:8009. (Some Nov 21–22 experiment runs routed Text/Image through the
omni @8009 to fit tri-modality queries on 4 GPUs; see those experiments'
reports — `revision/exp/R1.D5.1/` — for the disclosed deviation.)

### Benchmark

Evaluated on [SemBench](https://sembench.ngrok.io/):

| Dataset    | Scale Factor | Note                                            |
| ---------- | ------------ | ----------------------------------------------- |
| Movie      | 2000         | official universe at `data/movie_sf_2000/`    |
| Wildlife   | 200          |                                                 |
| E-Commerce | 2000         | SemBench uses 500; LiteDBX uses 2000            |
| Medical    | 11112        |                                                 |
| MMQA       | 200          | two universes: `mmqa/movie`, `mmqa/airport` |
| Cars       | 19672        |                                                 |

### Query Mapping

41 queries in scope. SemBench numbering is authoritative; the
paper's old per-dataset renumbering is retired.

| SemBench              | LiteDBX (repo qid)                                                    |
| --------------------- | --------------------------------------------------------------------- |
| Movie.Q1–Q4, Q8      | movie.Q1–Q4, Q8 (Q3 count, Q4 ratio, Q8 group-count added)           |
| Wildlife.Q1–Q10      | animals.Q1–Q10 (Q7 pre-existing; +9 new)                             |
| E-Commerce.Q1, Q2, Q3 | ecomm.Q1, Q2, Q13                                                     |
| MMQA.Q1–Q5           | mmqa.Q3a, Q3f, Q6a, Q6b, Q6c                                          |
| Medical.Q1–Q9        | medical.Q1–Q9 (+5 new: Q2 audio, Q4 AVG, Q5 count, Q6/Q7 multimodal) |
| Cars.Q1–Q9           | cars.Q1–Q9 (new dataset)                                             |

### Evaluation Notes

1. **Aggregation queries are in scope** since the domain expansion: scalar/group aggregates are
   evaluated by relative error and reported as `quality = 1/(1+rel_err) ∈ [0,1]` (non-F1); rowset
   filters use F1, argmax queries binary correctness.
2. **LIMIT clauses** are removed before execution (LIMIT optimization not supported).
