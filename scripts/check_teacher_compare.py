import json
from pathlib import Path
p = Path('/root/asr/data/results')
a = [json.loads(line) for line in (p / 'maleo-cvdev-350.jsonl').read_text(encoding='utf-8').splitlines()]
b = [json.loads(line) for line in (p / 'cv27-id-stage4-cvdev.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(a) == len(b) == 350
assert [(r['audio'], r['reference']) for r in a] == [(r['audio'], r['reference']) for r in b]
assert all(r['hypothesis'].strip() for r in a)
print('350 matching audio/reference pairs; teacher hypotheses nonempty')
