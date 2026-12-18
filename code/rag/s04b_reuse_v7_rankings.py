"""After s04_retrieve.py: give the core questions (unchanged since the v7 runs) their v7 rankings and score rows,
so the rerun differs from v7 only by the document-aware reader input. Recomputed ColQwen scores differ by
<= 0.56 (bf16 batch padding), which swaps near-ties. Other batches keep the recomputed rankings."""
import json, numpy as np, pathlib
R = pathlib.Path(__file__).resolve().parent
O, N = R.parent / "rag_www/work/retrieval", R / "work/retrieval"
# core questions whose text is unchanged since v7; the 12 edited on 2026-12-16 (edited_2026_12_16) keep the recomputed rankings
core = {q["qid"] for q in map(json.loads, open(R / "rag_batches/_full/batch1_core.jsonl")) if "edited_2026_12_16" not in q}
for f in ["colqwen", "vidorag_hybrid", "bge_m3", "bm25"]:
    old = {json.loads(l)["qid"]: l for l in open(O / f"{f}.jsonl")}
    rows = [old[json.loads(l)["qid"]] if json.loads(l)["qid"] in core else l for l in open(N / f"{f}.jsonl")]
    open(N / f"{f}.jsonl", "w").writelines(rows)
qo, qn = json.load(open(O / "qids.json")), json.load(open(N / "qids.json"))
io = {q: i for i, q in enumerate(qo)}
for f in ["colqwen", "bge_m3", "bm25"]:
    so, sn = np.load(O / f"scores_{f}.npy"), np.load(N / f"scores_{f}.npy")
    for i, q in enumerate(qn):
        if q in core:
            sn[i] = so[io[q]]
    np.save(N / f"scores_{f}.npy", sn)
print("core questions given v7 rankings:", len(core), "of", len(qn))
