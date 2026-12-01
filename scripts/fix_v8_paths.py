"""Fix mixed-v8 paths: atika -> ../atika-<cat>, v2 replay -> ../english-v2. Verify all exist."""
import json
from pathlib import Path

BASE = Path("/root/asr/data/pilot/mixed-v8")
CATS = ["Clarification", "Conditional", "Confirmation", "Declarative", "Exclamatory",
        "Imperative", "Interrogative", "Negation", "Persuasive", "Rhetorical", "Scheduling"]

index = {}
for c in CATS:
    for line in open(f"/root/asr/data/pilot/atika-{c}/train.jsonl"):
        if line.strip():
            d = json.loads(line)
            index[d["audio"]] = c

v2files = {p.name for p in Path("/root/asr/data/pilot/english-v2/audio").iterdir()}

fixed, fa, fv2, unres = [], 0, 0, 0
for line in open(BASE / "train.jsonl"):
    if not line.strip():
        continue
    r = json.loads(line)
    if r["audio"].startswith("audio/"):
        name = r["audio"].split("/", 1)[1]
        if r.get("speaker_id") and r["audio"] in index:
            r["audio"] = f"../atika-{index[r['audio']]}/{r['audio']}"
            fa += 1
        elif r.get("language") == "en" and name in v2files:
            r["audio"] = f"../english-v2/{r['audio']}"
            fv2 += 1
        else:
            unres += 1
    fixed.append(json.dumps(r, ensure_ascii=False))

(BASE / "train.jsonl").write_text("\n".join(fixed) + "\n", encoding="utf-8")
missing = sum(1 for line in fixed if not (BASE / json.loads(line)["audio"]).exists())
print(f"atika {fa} v2 {fv2} unresolved {unres} missing {missing}")
