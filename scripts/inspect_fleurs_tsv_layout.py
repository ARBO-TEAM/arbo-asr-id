"""Inspect FLEURS train/dev field consistency, without reading test data."""
import csv
from collections import Counter
from pathlib import Path

base = Path(r'E:\test\test-asr\data\upstream\fleurs-70bb2e84\data\id_id')
for split in ('train', 'dev'):
    path = base / f'{split}.tsv'
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
    print(split, 'rows', len(rows), 'field_counts', dict(Counter(map(len, rows))))
    print('example field lengths:', [len(x) for x in rows[0]])
