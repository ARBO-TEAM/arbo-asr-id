"""Score paired dev predictions with the same references and normalization."""
import json
from pathlib import Path
import sys

root = Path('/root/asr')
sys.path.insert(0, str(root / 'scripts'))
from evaluate import corpus_error


def load(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


for dataset in ('cvdev', 'fleurs'):
    base_name = f'cv27-id-stage4-{dataset}' + ('-corrected' if dataset == 'fleurs' else '')
    baseline = load(root / 'data/results' / (base_name + '.jsonl'))
    candidate = load(root / 'data/results' / f'fleurs-corrected-stage4-{dataset}.jsonl')
    if len(baseline) != 350 or len(candidate) != 350:
        raise ValueError(f'{dataset}: unexpected prediction count')
    if [(x['audio'], x['reference']) for x in baseline] != [(x['audio'], x['reference']) for x in candidate]:
        raise ValueError(f'{dataset}: audio or references differ')
    for name, rows in (('baseline', baseline), ('corrected training', candidate)):
        if any(not x['hypothesis'].strip() for x in rows):
            raise ValueError(f'{dataset}: empty hypothesis')
        edits, words = corpus_error([(x['reference'], x['hypothesis'], 'id') for x in rows])
        print(f'{dataset} {name}: {100 * edits / words:.3f}% ({edits}/{words})')
