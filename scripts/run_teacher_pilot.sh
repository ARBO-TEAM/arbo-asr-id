#!/bin/bash
set -euo pipefail
cd /root/asr
for path in data/results/maleo-train-500.jsonl data/pilot/cv27-id/mixed-id-teacher-pilot.jsonl data/results/cv27-teacher-pilot.safetensors data/results/cv27-teacher-pilot.cact data/results/cv27-teacher-pilot-cvdev.jsonl data/results/cv27-teacher-pilot-fleurs.jsonl; do
  test ! -e "$path" || { printf 'Refusing overwrite: %s\n' "$path"; exit 1; }
done
python3 -I /mnt/e/test/test-asr/scripts/teacher_transcribe.py data/pilot/cv27-id/train.jsonl /root/asr/models/maleo-whisper-tiny-id-q8.bin data/results/maleo-train-500.jsonl --limit 500
.venv-whistle/bin/python -I /mnt/e/test/test-asr/scripts/build_teacher_pilot.py
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv-whistle/bin/cactus whistle finetune data/pilot/cv27-id/mixed-id-teacher-pilot.jsonl data/pilot/cv27-id/dev-350.jsonl data/pilot/mixed-v7/fleurs-val-id.jsonl --language id --epochs 1 --batch-size 8 --lr 3e-5 --lora-rank 8 --lora-alpha 16 --resume-from data/results/cv27-id-stage3.safetensors --out data/results/cv27-teacher-pilot.safetensors
.venv-whistle/bin/cactus whistle build --lora data/results/cv27-teacher-pilot.safetensors --out data/results/cv27-teacher-pilot.cact
.venv-whistle/bin/python scripts/transcribe.py data/pilot/cv27-id/dev-350.jsonl --weights data/results/cv27-teacher-pilot.cact --language id --out data/results/cv27-teacher-pilot-cvdev.jsonl
.venv-whistle/bin/python scripts/transcribe.py data/pilot/mixed-v7/fleurs-val-id.jsonl --weights data/results/cv27-teacher-pilot.cact --language id --out data/results/cv27-teacher-pilot-fleurs.jsonl
printf 'TEACHER_PILOT_COMPLETE\n'
