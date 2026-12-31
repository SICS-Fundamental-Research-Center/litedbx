#!/usr/bin/env bash
# LiteDBX static benchmark (paper Table E1-a): every retrieval query is built
# on its own from the full data under the default parameters and seed 106.
#
#   ./static_query.sh --lite     text-only retrieval queries, one local model
#   ./static_query.sh --full     every retrieval query (text, image, audio, multimodal)
#
# Other options go to query_bench/bench.py --help, e.g.
#   --cold            fresh build even for a repeated query
#   --gpus 2,3        GPU pool for the local models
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
  echo "usage: $0 --lite | --full [--cold] [--gpus 2,3] [--queries ...]" >&2
  exit 2
fi
if [ -x .venv/bin/python ]; then py=.venv/bin/python; else py=python3; fi
exec "$py" query_bench/bench.py --mode static --scope "$scope" "${args[@]+"${args[@]}"}"
