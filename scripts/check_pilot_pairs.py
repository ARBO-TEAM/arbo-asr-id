import json
from pathlib import Path
base = Path('/root/asr/data/results')
for suffix in ('cvdev', 'fleurs'):
    def load(name):
        return [json.loads(line) for line in (base / name).read_text(encoding='utf-8').splitlines()]
    a = load(f'cv27-teacher-pilot-{suffix}.jsonl')
    b = load(f'cv27-id-stage4-{suffix}.jsonl')
    assert len(a) == len(b) == 350
    assert [(r['audio'], r['reference']) for r in a] == [(r['audio'], r['reference']) for r in b]
    print(f'{suffix}: 350 matching audio/reference pairs')
