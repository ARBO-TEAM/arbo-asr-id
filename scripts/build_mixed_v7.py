"""Build mixed-v7 session-1 manifest: FLEURS (unique language) + Atika sample (speaker variety) + EN replay ~50%."""
import json
import random
from collections import defaultdict
from pathlib import Path

random.seed(7)
OUT = Path("data/pilot/mixed-v7")
OUT.mkdir(parents=True, exist_ok=True)

def rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

fleurs = rows("data/pilot/mixed-v6/verbatim-fleurs.jsonl")
fleurs_id = [r for r in fleurs if r.get("language") == "id"]
replay_pool = rows("data/pilot/english-v2/all-replay.jsonl")

# Atika: sample 950 clips per category (even spread, train split only)
cats = ["Clarification", "Conditional", "Confirmation", "Declarative", "Exclamatory",
        "Imperative", "Interrogative", "Negation", "Persuasive", "Rhetorical", "Scheduling"]
atika = []
for c in cats:
    pool = rows(f"data/pilot/atika-{c}/train.jsonl")
    atika += random.sample(pool, 950)

# EN replay to ~50% of total
primary = fleurs_id + atika
wanted = len(primary)  # 50% ratio
replay = [replay_pool[i % len(replay_pool)] for i in random.sample(range(wanted * 3), wanted)] if wanted > len(replay_pool) else random.sample(replay_pool, wanted)

train = primary + replay
random.shuffle(train)
(OUT / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")

# val sets reused from mixed-v6 (unchanged)
for name in ("val-id.jsonl", "val-en.jsonl", "fleurs-val-id.jsonl"):
    (OUT / name).write_text(Path(f"data/pilot/mixed-v6/{name}").read_text(encoding="utf-8"), encoding="utf-8")

print(f"id primary: {len(primary)} (fleurs {len(fleurs_id)} + atika {len(atika)}), replay: {len(replay)}, total: {len(train)}")
