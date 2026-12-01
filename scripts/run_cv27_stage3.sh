#!/bin/bash
set -euo pipefail
cd /root/asr
for path in data/results/cv27-id-stage3.safetensors data/results/cv27-id-stage3.cact data/results/cv27-id-stage3-cvdev.jsonl data/results/cv27-id-stage3-fleurs.jsonl; do
  test ! -e "$path" || { printf 'Refusing overwrite: %s\n' "$path"; exit 1; }
done
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv-whistle/bin/cactus whistle finetune data/pilot/cv27-id/mixed-id-stage2.jsonl data/pilot/cv27-id/dev-350.jsonl data/pilot/mixed-v7/fleurs-val-id.jsonl --language id --epochs 1 --batch-size 8 --lr 3e-5 --lora-rank 8 --lora-alpha 16 --resume-from data/results/cv27-id-stage2.safetensors --out data/results/cv27-id-stage3.safetensors
.venv-whistle/bin/cactus whistle build --lora data/results/cv27-id-stage3.safetensors --out data/results/cv27-id-stage3.cact
.venv-whistle/bin/python scripts/transcribe.py data/pilot/cv27-id/dev-350.jsonl --weights data/results/cv27-id-stage3.cact --language id --out data/results/cv27-id-stage3-cvdev.jsonl
.venv-whistle/bin/python scripts/transcribe.py data/pilot/mixed-v7/fleurs-val-id.jsonl --weights data/results/cv27-id-stage3.cact --language id --out data/results/cv27-id-stage3-fleurs.jsonl
printf 'CV27_STAGE3_COMPLETE\n'
