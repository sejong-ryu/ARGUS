#!/bin/bash
set -e

# ---- environment activate ----
conda activate argus

# ---- project root ----
PROJECT_ROOT=/path/to/project
cd ${PROJECT_ROOT}/src_QAs

run () {
  echo "======================================"
  echo "Running model: $1, dataset: $2, mode: $3, gen: $4, seed: $5, ratio: $6, numk: $7, layer: $8"
  echo "======================================"

  python ARGUS.py \
    --model "$1" \
    --data "$2" \
    --mode "$3" \
    --gen $4 \
    --seed $5 \
    --ratio $6 \
    --numk $7 \
    --layer $8
}

# ---- runs ----
run meta-llama/Llama-2-7b-hf HotpotQA test 20 0 1.0 3 32
