#!/bin/bash
set -euo pipefail
cd /root/asr
for name in ses2bal cv27stage2; do
  out="data/results/cv27-full-dev-${name}.jsonl"
  test ! -e "$out" || { printf 'Refusing overwrite: %s\n' "$out"; exit 1; }
  if test "$name" = ses2bal; then model=data/results/ses2-bal.cact; else model=data/results/cv27-id-stage2.cact; fi
  .venv-whistle/bin/python scripts/transcribe.py data/pilot/cv27-id/dev.jsonl --weights "$model" --language id --out "$out"
  .venv-whistle/bin/python scripts/evaluate.py "$out"
done
printf 'CV_FULL_DEV_COMPLETE\n'
