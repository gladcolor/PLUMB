# Split the dumped conversation entries into translation chunks for parallel agents.
import json
from pathlib import Path

SP = Path(r"C:\tmp\claude\d--OneDrive-Emory-OneDrive---Emory-Research-doc-larvae\0479dfe9-e809-4015-83ec-f5779c142287\scratchpad")
dump = json.loads((SP / "entries.json").read_text(encoding="utf-8"))

items = []
for s in dump:
    for e in s["entries"]:
        if e["kind"] in ("user", "assistant", "command", "note") and e["text"].strip():
            items.append({"id": e["id"], "kind": e["kind"], "en": e["text"]})

MAX = 14000  # chars per chunk
chunks, cur, size = [], [], 0
for it in items:
    n = len(it["en"])
    if cur and size + n > MAX:
        chunks.append(cur)
        cur, size = [], 0
    cur.append(it)
    size += n
if cur:
    chunks.append(cur)

cd = SP / "zh_chunks"
cd.mkdir(exist_ok=True)
for old in cd.glob("chunk_*.json"):
    old.unlink()
for i, ch in enumerate(chunks):
    (cd / f"chunk_{i:03d}.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")

total = sum(len(it["en"]) for it in items)
print(f"entries={len(items)} total_chars={total} chunks={len(chunks)}")
