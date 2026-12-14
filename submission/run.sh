#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

latest() { ls -d "$1"/checkpoint-* | sort -V | tail -1; }

python submission/prep.py
python submission/eval.py

halo launch sft submission/sft.yaml
SFT=$(latest submission/output/qwen3-4b-schema-sft)
halo run merge-peft-adapters --adapter_dir "$SFT" --output_dir submission/output/qwen3-4b-schema-sft-merged
python submission/eval.py "$SFT"

halo launch smpo submission/smpo.yaml
python submission/eval.py "$(latest submission/output/qwen3-4b-schema-smpo)"
