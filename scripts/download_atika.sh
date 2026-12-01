#!/bin/bash
# Download all missing Atika88 category tars with retry+resume.
set -u
cd /mnt/e/test/test-asr/data/upstream/indonesian-asr-97a862f3/data/audio_shards/by_category
for c in Clarification Conditional Confirmation Declarative Exclamatory Interrogative Negation Persuasive Rhetorical Scheduling; do
  if [ -f "$c.tar" ]; then echo "SKIP $c"; continue; fi
  echo "== $c $(date +%T)"
  curl -sL --retry 8 --retry-delay 5 --retry-all-errors -C - \
    -o "$c.tar.part" \
    "https://huggingface.co/datasets/Atika88/Indonesian-ASR-11-Class-Dataset/resolve/main/data/audio_shards/by_category/$c.tar" \
    && mv "$c.tar.part" "$c.tar" && echo "OK $c"
done
echo ALL10DONE
