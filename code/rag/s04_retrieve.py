"""Step 4 (GPU, minutes): fixed retrieval runs for all questions, with the date filter.

Writes, under work/retrieval/:
  scores_{colqwen,bge_m3,bm25}.npy   full score matrices (questions x pages) + qids.json
  colqwen.jsonl         naive retrieval (T1/V1 = M3DocRAG-style)
  vidorag_hybrid.jsonl  ViDoRAG dynamic hybrid retrieval: ColQwen + BGE-M3-on-OCR (T2/V2)
  bm25.jsonl, bge_m3.jsonl   retrieval-only rows
Each jsonl row: {qid, pids: [...ranked page ids...]}.
These runs do not depend on the reader LLM, so they are shared by all model sizes.
"""
import argparse
import json

import numpy as np

import config as C
from common import load_ocr, load_pages, load_questions, eligible
from retrievers import BGEM3, BM25, ColQwen, rank_eligible, vidorag_hybrid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)
    pages, ocr, qs = load_pages(), load_ocr(), load_questions("all")
    texts = [q["question"] for q in qs]
    mask = np.array([[eligible(p, q["date_asked"]) for p in pages] for q in qs])

    cq = ColQwen(a.device).load_index()
    s_cq = cq.scores(texts)
    del cq
    bge = BGEM3(a.device)
    s_bge = bge.embed(texts) @ np.load(C.BGE_EMB).T
    bm = BM25([ocr[p["pid"]] for p in pages])
    s_bm = np.stack([bm.scores(t) for t in texts])

    json.dump([q["qid"] for q in qs], open(C.RETRIEVAL_DIR / "qids.json", "w"))
    for name, s in [("colqwen", s_cq), ("bge_m3", s_bge), ("bm25", s_bm)]:
        np.save(C.RETRIEVAL_DIR / f"scores_{name}.npy", s.astype(np.float32))

    runs = {k: open(C.RETRIEVAL_DIR / f"{k}.jsonl", "w") for k in ["colqwen", "bge_m3", "bm25", "vidorag_hybrid"]}
    for i, q in enumerate(qs):
        r_cq = rank_eligible(s_cq[i], mask[i])
        r_bge = rank_eligible(s_bge[i], mask[i])
        r_bm = rank_eligible(s_bm[i], mask[i])
        hy = vidorag_hybrid(r_cq, s_cq[i], r_bge, s_bge[i], topk=C.HYBRID_TOPK)
        for k, idx in [("colqwen", r_cq), ("bge_m3", r_bge), ("bm25", r_bm), ("vidorag_hybrid", hy)]:
            runs[k].write(json.dumps({"qid": q["qid"], "pids": [pages[j]["pid"] for j in idx]}) + "\n")
    for f in runs.values():
        f.close()
    print(f"{len(qs)} questions; mean eligible pages {mask.sum(1).mean():.0f}/{len(pages)}")


if __name__ == "__main__":
    main()
