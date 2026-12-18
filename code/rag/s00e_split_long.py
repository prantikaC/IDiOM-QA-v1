"""Move long-evidence questions (gold evidence on more than C.LONG_GOLD_PAGES pages) out of their batches into
rag_batches/batch0long_evidence.jsonl, which keeps the 20-page budget (common.page_budget); all other batches use 10.
Run after s00b/s00c/s00d. Order inside the long batch: by source batch (hardest first), then source order."""
import json
import config as C

files = sorted(C.BATCH_DIR.glob("batch*.jsonl"))
assert not any(f.stem.startswith(C.LONG_BATCH) for f in files), "already split"
long_rows = []
for f in files:
    rows = [json.loads(l) for l in open(f)]
    keep = []
    for r in rows:
        n = sum(len(e.get("pages", [])) for e in r.get("evidence") or [])
        if n > C.LONG_GOLD_PAGES:
            r.setdefault("flags", [])
            long_rows.append(r)
        else:
            keep.append(r)
    with open(f, "w") as fh:
        for r in keep:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{f.name}: {len(rows)} -> {len(keep)}")
out = C.BATCH_DIR / f"{C.LONG_BATCH}_evidence.jsonl"
with open(out, "w") as fh:
    for r in long_rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{out.name}: {len(long_rows)}")
