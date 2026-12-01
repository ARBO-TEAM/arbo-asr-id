"""Replace selected human transcripts with teacher labels for an auditable pilot."""
import json
import random
from pathlib import Path
from whisper_normalizer.basic import BasicTextNormalizer

base = Path('/root/asr/data/pilot/cv27-id')
teacher = Path('/root/asr/data/results/maleo-train-500.jsonl')
output = base / 'mixed-id-teacher-pilot.jsonl'
normalize = BasicTextNormalizer()


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            nxt[j] = min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + (x != y))
        row = nxt
    return row[-1]


assert distance(['a', 'b'], ['a', 'c']) == 1
labels = {}
for line in teacher.read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    ref, hyp = normalize(r['reference']).split(), normalize(r['hypothesis']).split()
    if len(ref) >= 3 and hyp and distance(ref, hyp) / len(ref) <= 0.25:
        key = str((base / r['audio']).resolve(strict=True))
        if key in labels:
            raise ValueError('Duplicate teacher audio')
        labels[key] = (r['reference'], r['hypothesis'].strip())

if len(labels) < 50:
    raise ValueError(f'Only {len(labels)} teacher labels passed filtering')
rows = []
replaced = 0
for line in (base / 'mixed-id-stage2.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    key = str(Path(r['audio']).resolve(strict=True))
    if key in labels:
        ref, hyp = labels.pop(key)
        if r['text'] != ref:
            raise ValueError('Teacher reference mismatch')
        r['text'] = hyp
        r['label_source'] = 'maleo-whisper-tiny-id-q8'
        replaced += 1
    rows.append(r)
if labels:
    raise ValueError(f'{len(labels)} selected clips missing from mixed train')
random.Random(27).shuffle(rows)
with output.open('x', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'training rows {len(rows)}, replaced human labels with teacher labels {replaced}', flush=True)
