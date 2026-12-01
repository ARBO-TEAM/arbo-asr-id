#!/bin/bash
set -euo pipefail
cd /root/asr
while systemctl is-active --quiet cv27-prepare.service; do sleep 10; done
test -f data/pilot/cv27-id/COMPLETE || { printf 'Preparation failed or did not finish\n'; exit 1; }
test ! -e data/results/cv27-id-stage1.safetensors || { printf 'Candidate already exists; refusing overwrite\n'; exit 1; }
test ! -e data/results/cv27-id-stage1.cact || { printf 'Runtime already exists; refusing overwrite\n'; exit 1; }
.venv-whistle/bin/python -I -c 'import json,random,pathlib; p=pathlib.Path("data/pilot/cv27-id"); rows=[json.loads(x) for x in (p/"dev.jsonl").read_text(encoding="utf-8").splitlines()]; assert len(rows)==3497; rows=random.Random(27).sample(rows,350); f=p/"dev-350.jsonl"; f.open("x",encoding="utf-8").write("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)); print("sampled dev",len(rows),flush=True)'
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv-whistle/bin/cactus whistle finetune data/pilot/cv27-id/train.jsonl data/pilot/cv27-id/dev-350.jsonl data/pilot/mixed-v7/fleurs-val-id.jsonl --language id --epochs 1 --batch-size 8 --lr 5e-5 --lora-rank 8 --lora-alpha 16 --resume-from data/results/ses2-bal.safetensors --out data/results/cv27-id-stage1.safetensors
.venv-whistle/bin/cactus whistle build --lora data/results/cv27-id-stage1.safetensors --out data/results/cv27-id-stage1.cact
.venv-whistle/bin/python scripts/transcribe.py data/pilot/cv27-id/dev-350.jsonl --weights data/results/cv27-id-stage1.cact --language id --out data/results/cv27-id-stage1-cvdev.jsonl
.venv-whistle/bin/python scripts/transcribe.py data/pilot/mixed-v7/fleurs-val-id.jsonl --weights data/results/cv27-id-stage1.cact --language id --out data/results/cv27-id-stage1-fleurs.jsonl
printf 'CV27_STAGE1_COMPLETE\n'
