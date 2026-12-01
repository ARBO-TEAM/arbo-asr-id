#!/bin/bash
set -euo pipefail
cd /root/asr
exec .venv-whistle/bin/python -I /mnt/e/test/test-asr/scripts/prepare_cv27.py /mnt/e/test/test-asr/data/upstream/common-voice-id-27/common-voice-id-27.tar.gz /root/asr/data/pilot/cv27-id
