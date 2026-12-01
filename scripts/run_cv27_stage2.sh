#!/bin/bash
set -euo pipefail
cd /root/asr
for path in data/pilot/cv27-id/mixed-id-stage2.jsonl data/results/cv27-id-stage2.safetensors data/results/cv27-id-stage2.cact data/results/cv27-id-stage2-cvdev.jsonl data/results/cv27-id-stage2-fleurs.jsonl; do
  test ! -e "$path" || { printf 'Refusing overwrite: %s\n' "$path"; exit 1; }
done
.venv-whistle/bin/python -I -c 'import json,pathlib,random; out=pathlib.Path("data/pilot/cv27-id/mixed-id-stage2.jsonl"); rows=[]
for name in ["data/pilot/cv27-id/train.jsonl","data/pilot/mixed-v6/verbatim-fleurs.jsonl"]:
 p=pathlib.Path(name)
 for line in p.read_text(encoding="utf-8").splitlines():
  r=json.loads(line)
  if r["language"]!="id": continue
  r["audio"]=str((p.parent/r["audio"]).resolve()); assert pathlib.Path(r["audio"]).is_file(); rows.append(r)
random.Random(27).shuffle(rows)
with out.open("x",encoding="utf-8") as f:
 for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
print("mixed training clips",len(rows),flush=True)'
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv-whistle/bin/cactus whistle finetune data/pilot/cv27-id/mixed-id-stage2.jsonl data/pilot/cv27-id/dev-350.jsonl data/pilot/mixed-v7/fleurs-val-id.jsonl --language id --epochs 1 --batch-size 8 --lr 3e-5 --lora-rank 8 --lora-alpha 16 --resume-from data/results/cv27-id-stage1.safetensors --out data/results/cv27-id-stage2.safetensors
.venv-whistle/bin/cactus whistle build --lora data/results/cv27-id-stage2.safetensors --out data/results/cv27-id-stage2.cact
.venv-whistle/bin/python scripts/transcribe.py data/pilot/cv27-id/dev-350.jsonl --weights data/results/cv27-id-stage2.cact --language id --out data/results/cv27-id-stage2-cvdev.jsonl
.venv-whistle/bin/python scripts/transcribe.py data/pilot/mixed-v7/fleurs-val-id.jsonl --weights data/results/cv27-id-stage2.cact --language id --out data/results/cv27-id-stage2-fleurs.jsonl
printf 'CV27_STAGE2_COMPLETE\n'
