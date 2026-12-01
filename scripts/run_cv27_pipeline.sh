#!/bin/bash
set -euo pipefail
cd /root/asr
if test -e data/pilot/cv27-id; then
  if test -f data/pilot/cv27-id/COMPLETE; then
    printf 'Existing complete preparation found\n'
  else
    old="data/pilot/cv27-id-incomplete-$(date +%Y%m%d-%H%M%S)"
    test ! -e "$old"
    mv data/pilot/cv27-id "$old"
    printf 'Preserved incomplete preparation: %s\n' "$old"
  fi
fi
if ! test -f data/pilot/cv27-id/COMPLETE; then
  bash /mnt/e/test/test-asr/scripts/run_cv27_prepare.sh
fi
bash /mnt/e/test/test-asr/scripts/run_cv27_stage1.sh
