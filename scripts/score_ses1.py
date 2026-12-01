import json

def wer(path):
    e = u = n = 0
    for line in open(path):
        row = json.loads(line)
        if "edits" in row:
            e += row["edits"]
            u += row["units"]
            n += 1
    return e / u if u else -1.0, n

for name in ["ses1-en", "ses1-fleurs-id", "ses1-atika-id"]:
    w, n = wer(f"data/results/{name}.jsonl")
    print(name, round(w, 4), n)
