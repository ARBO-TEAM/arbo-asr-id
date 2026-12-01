"""Report FLEURS train/dev transcript tabs and their effect on normalized WER."""
import json
from pathlib import Path
import sys

sys.path.insert(0, '/root/asr/scripts')
from evaluate import corpus_error

root = Path('/root/asr/data')
for name in ('pilot/fleurs-v2/id-train.jsonl', 'pilot/fleurs-v2/id-val.jsonl', 'pilot/mixed-v6/verbatim-fleurs.jsonl'):
    rows = [json.loads(line) for line in (root / name).read_text(encoding='utf-8').splitlines()]
    print(name, 'rows', len(rows), 'tab_text_rows', sum('\t' in r['text'] for r in rows))
for name in ('cv27-id-stage4-fleurs', 'cv27-teacher-pilot-fleurs'):
    rows = [json.loads(line) for line in (root / 'results' / (name + '.jsonl')).read_text(encoding='utf-8').splitlines()]
    pairs = [(r['reference'], r['hypothesis'], 'id') for r in rows]
    filtered = [p for p in pairs if '\t' not in p[0]]
    cleaned = [(p[0].split('\t', 1)[0], p[1], p[2]) for p in pairs]
    print(name, 'with_tab', sum('\t' in p[0] for p in pairs))
    for label, seq in (('all', pairs), ('excluded_tab', filtered), ('prefix_only_exploratory', cleaned)):
        edits, words = corpus_error(seq)
        print(label, 'rows', len(seq), 'edits', edits, 'words', words, 'wer', round(100 * edits / words, 3))
