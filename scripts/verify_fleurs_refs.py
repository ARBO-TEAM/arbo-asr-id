"""Compare train/dev FLEURS references to the original TSV; never reads test."""
import csv
import json
from pathlib import Path

origin = Path('/mnt/e/test/test-asr/data/upstream/fleurs-70bb2e84/data/id_id')
base = Path('/root/asr/data/pilot/fleurs-v2')
for split, manifest in [('train', 'id-train.jsonl'), ('dev', 'id-val.jsonl')]:
    with (origin / (split + '.tsv')).open(encoding='utf-8', newline='') as f:
        source = {r[1]: r[3] for r in csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)}
    rows = [json.loads(line) for line in (base / manifest).read_text(encoding='utf-8').splitlines()]
    match = prefix = other = 0
    examples = []
    for r in rows:
        expected = source.get(r['fleurs_id'])
        if expected is None:
            raise ValueError('Source file ID missing')
        if r['text'] == expected:
            match += 1
        elif '\t' in r['text'] and r['text'].split('\t', 1)[0] == expected:
            prefix += 1
            if len(examples) < 2:
                examples.append({'source': expected[:120], 'extra': r['text'].split('\t', 1)[1][:120]})
        else:
            other += 1
    print(split, 'total', len(rows), 'exact', match, 'prefix_matches_source', prefix, 'other', other)
    for x in examples:
        print(json.dumps(x, ensure_ascii=False))
