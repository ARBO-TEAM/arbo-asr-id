#!/bin/bash
# Extract all Atika88 categories into per-category manifests.
set -u
cd /mnt/e/test/test-asr
META=data/upstream/indonesian-asr-97a862f3/metadata/dataset_metadata_public.csv
TARS=data/upstream/indonesian-asr-97a862f3/data/audio_shards/by_category
PY=.venv-whistle/bin/python
for c in Clarification Conditional Confirmation Declarative Exclamatory Imperative Interrogative Negation Persuasive Rhetorical Scheduling; do
  OUT=data/pilot/atika-$c
  if [ -f "$OUT/train.jsonl" ]; then echo "SKIP $c"; continue; fi
  echo "== $c $(date +%T)"
  $PY scripts/prepare_atika.py "$OUT" --tar "$TARS/$c.tar" --metadata "$META" --category "$c" || echo "FAIL $c"
done
echo ALLEXTRACTED
