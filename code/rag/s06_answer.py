"""Step 6: single-pass systems T1-T3 / V1-V3 (one reader call per question; graph adds one filter call).

  python s06_answer.py --system naive  --modality vision --model Qwen/Qwen3.5-2B --batch batch1
  python s06_answer.py --system hybrid --modality text   --model Qwen/Qwen3.5-9B --batch all
  python s06_answer.py --system graph  --modality vision --model Qwen/Qwen3.5-4B --batch batch2

  DOCUMENT-AWARE RERUN (2026-12-16): every system's page ranking is turned into whole short OMs by
  common.doc_groups (10 pages; 20 in the long-evidence batch, see common.page_budget); one document number per OM, pages labelled "page p of N";
  reader max_tokens 2048.
  naive  = M3DocRAG-style: ColQwen2.5 ranking (retrieval/colqwen.jsonl)
  hybrid = ViDoRAG dynamic hybrid retrieval (ColQwen + BGE-M3/OCR), 6-20 pages (retrieval/vidorag_hybrid.jsonl)
  graph  = HippoRAG 2 over the OCR graph, ColQwen as dense passage score; its fact filter runs on --model; top-k pages
  modality text = reader gets the OCR text of the pages; vision = reader gets the page images.
Writes work/answers/<system>_<modality>_<model>.jsonl (resumable; errored questions are retried).
"""
import argparse
import asyncio
import json
import time

import numpy as np

import config as C
from common import (append_jsonl, attach_evidence, chat, doc_groups, page_budget, done_ids, eligible, load_ocr, load_pages, load_questions,
                    make_client, model_tag, parse_reader_json, read_jsonl, reader_messages, run_pool)

RUN_FILE = {"naive": "colqwen.jsonl", "hybrid": "vidorag_hybrid.jsonl"}


async def main_async(a):
    pages = load_pages()
    by_pid = {p["pid"]: p for p in pages}
    ocr = load_ocr()  # text readers read it; for vision it is only used to check evidence quotes
    qs = load_questions(a.batch)
    tag = model_tag(a.model)
    out = C.ANSWER_DIR / f"{a.system}_{a.modality}_{tag}.jsonl"
    done = done_ids(out)
    qs = [q for q in qs if q["qid"] not in done]
    if a.limit:
        qs = qs[: a.limit]
    print(f"{a.system}/{a.modality}/{tag}: {len(qs)} questions to answer -> {out}", flush=True)
    client = make_client(a.base_url)

    if a.system in RUN_FILE:
        runs = {r["qid"]: r["pids"] for r in read_jsonl(C.RETRIEVAL_DIR / RUN_FILE[a.system])}
    else:
        from hipporag2 import HippoRAG2
        from retrievers import BGEM3
        qids = json.load(open(C.RETRIEVAL_DIR / "qids.json"))
        cq_scores = dict(zip(qids, np.load(C.RETRIEVAL_DIR / "scores_colqwen.npy")))
        bge = BGEM3(a.device)
        hippo = HippoRAG2(lambda xs: bge.embed(xs, max_len=512))
        graph_run = C.RETRIEVAL_DIR / f"graph_{tag}.jsonl"
        graph_done = {r["qid"]: r for r in read_jsonl(graph_run)} if graph_run.exists() else {}

    async def work(q):
        t0 = time.time()
        rec = {"qid": q["qid"], "batch": q["batch"], "system": a.system, "modality": a.modality, "model": a.model}
        if a.system in RUN_FILE:
            pids = runs[q["qid"]]               # naive: ColQwen ranking (depth 50); hybrid: ViDoRAG's 6-20 pages
        else:
            if q["qid"] in graph_done:          # graph retrieval already computed for this model
                ranked, glog = graph_done[q["qid"]]["pids"], graph_done[q["qid"]].get("log")
            else:
                elig = {p["pid"] for p in pages if eligible(p, q["date_asked"])}
                ranked, glog = await hippo.retrieve(q["question"], elig, cq_scores[q["qid"]], client, a.model, chat)
                append_jsonl(graph_run, {"qid": q["qid"], "pids": ranked, "log": glog})
            rec["graph_log"] = glog
            pids = ranked
        # document-aware rerun: retrieved pages bring their OM's other pages, up to C.PAGE_BUDGET pages
        shown = doc_groups(pids, by_pid, page_budget(q))
        rec["page_budget"] = page_budget(q)
        rec["retrieved_pids"] = pids[:50]
        pids = [p["pid"] for g in shown for p in g]
        msgs = reader_messages(q["question"], q["date_asked"], shown, a.modality, ocr)
        raw, usage = await chat(client, a.model, msgs, max_tokens=a.max_tokens, json_mode=True)
        ans, ev, parsed = parse_reader_json(raw)
        rec.update(pids=pids, answer=ans, evidence=attach_evidence(ev, shown, ocr), parsed=parsed, raw=raw,
                   usage=usage, seconds=round(time.time() - t0, 2))
        append_jsonl(out, rec)
        return rec

    res = await run_pool(qs, work, a.concurrency)
    errs = [(q["qid"], e) for q, e in zip(qs, res) if isinstance(e, Exception)]
    for qid, e in errs[:5]:
        print("error", qid, repr(e)[:300])
    print(f"done: {len(qs) - len(errs)} answered, {len(errs)} errors (rerun to retry)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["naive", "hybrid", "graph"], required=True)
    ap.add_argument("--modality", choices=["text", "vision"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", default="all", help="batch1 .. batch4, or all")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=C.READER_MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=0, help="answer only the first N (smoke test)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
