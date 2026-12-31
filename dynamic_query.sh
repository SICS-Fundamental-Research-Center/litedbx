#!/usr/bin/env bash
# LiteDBX dynamic benchmark (paper Table E7-a): every retrieval query is
# certified on the first 60% of the data, then updated in one step to 80% and,
# independently, to 100%. The frozen rewrite is reused unless its certified
# error bound grows by more than eta (default 0.2); a refresh uses no new label.
#
#   ./dynamic_query.sh --lite     text-only retrieval queries, one local model
#   ./dynamic_query.sh --full     every retrieval query (text, image, audio, multimodal)
#
# Other options go to query_bench/bench.py --help, e.g.
#   --cold            fresh build even for a repeated query
#   --gpus 2,3        GPU pool for the local models
#   --eta 0.2         refresh threshold
#   --queries movie:Q1,mmqa:Q3a
set -euo pipefail
cd "$(dirname "$0")"
scope=""
args=()
for arg in "$@"; do
  case "$arg" in
    --lite) scope=lite ;;
    --full) scope=full ;;
    *) args+=("$arg") ;;
  esac
done
if [ -z "$scope" ]; then
  echo "usage: $0 --lite | --full [--cold] [--gpus 2,3] [--eta 0.2] [--queries ...]" >&2
  exit 2
fi
if [ -x .venv/bin/python ]; then py=.venv/bin/python; else py=python3; fi
exec "$py" query_bench/bench.py --mode dynamic --scope "$scope" "${args[@]+"${args[@]}"}"
