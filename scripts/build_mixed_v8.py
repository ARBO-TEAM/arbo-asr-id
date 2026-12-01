"""Build mixed-v8 session-2 manifest: FLEURS + Atika sample + expanded EN replay (v2+v3 pools), ~50%."""
import json
import random
from pathlib import Path

random.seed(8)
OUT = Path("data/pilot/mixed-v8")
OUT.mkdir(parents=True, exist_ok=True)

def rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

fleurs = [r for r in rows("data/pilot/mixed-v6/verbatim-fleurs.jsonl") if r.get("language") == "id"]
replay_v2 = rows("data/pilot/english-v2/all-replay.jsonl")
replay_v3 = [{"audio": f"../english-v3/{r['audio']}", "text": r["text"], "language": "en"}
             for r in rows("data/pilot/english-v3/train.jsonl")]

cats = ["Clarification", "Conditional", "Confirmation", "Declarative", "Exclamatory",
        "Imperative", "Interrogative", "Negation", "Persuasive", "Rhetorical", "Scheduling"]
atika = []
for c in cats:
    pool = rows(f"data/pilot/atika-{c}/train.jsonl")
    atika += random.sample(pool, 950)

primary = fleurs + atika
pool = replay_v2 + replay_v3
wanted = len(primary)  # 50% EN replay
replay = random.sample(pool, wanted) if wanted <= len(pool) else [pool[i % len(pool)] for i in random.sample(range(wanted * 2), wanted)]

train = primary + replay
random.shuffle(train)
(OUT / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")

for name in ("val-id.jsonl", "val-en.jsonl", "fleurs-val-id.jsonl"):
    (OUT / name).write_text(Path(f"data/pilot/mixed-v7/{name}").read_text(encoding="utf-8"), encoding="utf-8")

print(f"primary {len(primary)} (fleurs {len(fleurs)} + atika {len(atika)}), pool {len(pool)}, replay {len(replay)}, total {len(train)}")
# verify paths exist
import os
missing = sum(1 for r in train if not os.path.exists(Path("data/pilot/mixed-v8") / r["audio"]))
print("missing paths:", missing)
