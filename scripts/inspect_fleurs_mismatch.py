import csv,json
from pathlib import Path
source=Path('/mnt/e/test/test-asr/data/upstream/fleurs-70bb2e84/data/id_id/dev.tsv')
with source.open(encoding='utf8',newline='') as f:
 rows={r[1]:r for r in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE)}
for line in Path('/root/asr/data/pilot/fleurs-v2/id-val.jsonl').read_text(encoding='utf8').splitlines():
 r=json.loads(line); fields=rows[r['fleurs_id']]
 if r['text']!=fields[3]:
  print('source fields 2-4',repr(fields[2][:220]),repr(fields[3][:220]),repr(fields[4][:220]));print('manifest',repr(r['text'][:400]));break
