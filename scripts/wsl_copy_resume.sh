#!/bin/bash
# systemd oneshot unit body: resume the WSL-side copy (idempotent, rsync skips done files)
rsync -a /mnt/e/test/test-asr/data/pilot/ /root/asr/data/pilot/ \
  && rsync -a /mnt/e/test/test-asr/.venv-whistle/ /root/asr/.venv-whistle/ \
  && rsync -a /mnt/e/test/test-asr/scripts/ /root/asr/scripts/ \
  && touch /root/asr/copy.status
