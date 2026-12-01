"""Create corrected train/dev manifests and rescore stage4, without reading test data."""
import csv
import json
from pathlib import Path
import sys

root = Path('/root/asr')
source = Path('/mnt/e/test/test-asr/data/upstream/fleurs-70bb2e84/data/id_id')
sys.path.insert(0, str(root / 'scripts'))
from evaluate import corpus_error


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def references(split):
    result = {}
    with (source / f'{split}.tsv').open(encoding='utf-8', newline='') as f:
        for row in csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE):
            if len(row) != 7 or row[1] in result:
                raise ValueError(f'invalid or duplicate source row in {split}')
            result[row[1]] = row[3].strip()
    return result


def correct(rows, refs, expected, parent):
    seen = set()
    corrected = []
    changes = 0
    for original in rows:
        row = original.copy()
        if 'fleurs_id' in row:
            key = row['fleurs_id']
            if key in seen or key not in refs:
                raise ValueError(f'duplicate or missing FLEURS ID: {key}')
            seen.add(key)
            changes += row['text'] != refs[key]
            row['text'] = refs[key]
        if not (parent / row['audio']).is_file():
            raise ValueError(f"missing audio: {row['audio']}")
        if any(row[k] != original[k] for k in original if k != 'text'):
            raise AssertionError('changed non-text field')
        corrected.append(row)
    if len(seen) != expected:
        raise ValueError(f'expected {expected} FLEURS rows, got {len(seen)}')
    return corrected, changes


def write_new(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


train_path = root / 'data/pilot/cv27-id/mixed-id-stage2.jsonl'
dev_path = root / 'data/pilot/mixed-v7/fleurs-val-id.jsonl'
train_out = train_path.with_name('mixed-id-fleurs-corrected.jsonl')
dev_out = dev_path.with_name('fleurs-val-id-corrected.jsonl')
pred_out = root / 'data/results/cv27-id-stage4-fleurs-corrected.jsonl'
for path in (train_out, dev_out, pred_out):
    if path.exists():
        raise FileExistsError(path)
train, train_changes = correct(read_rows(train_path), references('train'), 2571, train_path.parent)
dev_original = read_rows(dev_path)
dev, dev_changes = correct(dev_original, references('dev'), 350, dev_path.parent)
if len(train) != 7570 or len(dev) != 350:
    raise ValueError('unexpected manifest size')
predictions = read_rows(root / 'data/results/cv27-id-stage4-fleurs.jsonl')
if len(predictions) != len(dev):
    raise ValueError('prediction count mismatch')
for pred, old, new in zip(predictions, dev_original, dev):
    if pred['audio'] != old['audio'] or pred['reference'] != old['text']:
        raise ValueError('prediction/manifest mismatch')
    pred['reference'] = new['text']
write_new(train_out, train)
write_new(dev_out, dev)
write_new(pred_out, predictions)
edits, words = corpus_error([(p['reference'], p['hypothesis'], 'id') for p in predictions])
print(f'train rows={len(train)} FLEURS corrected={train_changes}; dev rows={len(dev)} corrected={dev_changes}')
print(f'stage4 corrected FLEURS normalized WER={100 * edits / words:.3f}% ({edits}/{words})')
