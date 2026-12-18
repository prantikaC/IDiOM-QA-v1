"""Step 5: HippoRAG 2 graph over the OCR text of every page.

  python s05_graph.py openie --model Qwen/Qwen3.5-27B-FP8 --base-url http://localhost:8000/v1
  python s05_graph.py build

OpenIE is run once with the largest model (an offline, one-time step) and shared by all reader sizes.
Parsing follows the official code (bare-list NER answers accepted; cut-off JSON repaired; max tokens 2048/4096);
openie.jsonl keeps each page's raw NER and triple responses for auditing.
"""
import argparse
import asyncio
import json

import config as C
from common import append_jsonl, chat, load_ocr, load_pages, make_client, read_jsonl, run_pool
from hipporag2 import build_graph, openie_page, save_graph

OPENIE = C.GRAPH_DIR / "openie.jsonl"


async def do_openie(a):
    pages, ocr = load_pages(), load_ocr()
    done = {r["pid"] for r in read_jsonl(OPENIE)} if OPENIE.exists() else set()
    todo = [p for p in pages if p["pid"] not in done]
    print(f"OpenIE with {a.model}: {len(todo)} pages to do, {len(done)} done", flush=True)
    client = make_client(a.base_url)
    n = 0

    async def work(p):
        nonlocal n
        r = await openie_page(client, a.model, chat, p["pid"], ocr.get(p["pid"], ""))
        r["model"] = a.model
        append_jsonl(OPENIE, r)
        n += 1
        if n % 25 == 0:
            print(n, flush=True)
        return r

    res = await run_pool(todo, work, a.concurrency)
    errs = [e for e in res if isinstance(e, Exception)]
    print(f"done; {len(errs)} request errors" + (f": {errs[0]!r}" if errs else ""))
    rows = read_jsonl(OPENIE)
    print(json.dumps({"rows": len(rows), "no_entities": sum(not r["entities"] for r in rows),
                      "no_triples": sum(not r["triples"] for r in rows),
                      "parse_errors": sum(bool(r.get("errors")) for r in rows),
                      "ner_cut_off": sum((r.get("finish") or [None, None])[0] == "length" for r in rows),
                      "triples_cut_off": sum((r.get("finish") or [None, None])[1] == "length" for r in rows),
                      "triples_total": sum(len(r["triples"]) for r in rows)}))


def do_build(a):
    from retrievers import BGEM3
    pages = load_pages()
    rows = {r["pid"]: r for r in read_jsonl(OPENIE)}
    missing = [p["pid"] for p in pages if p["pid"] not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} pages have no OpenIE output yet; rerun `openie`")
    bge = BGEM3(a.device)
    g, state, ent_emb, fact_emb = build_graph(rows, pages, lambda xs: bge.embed(xs, bs=64, max_len=128))
    save_graph(g, state, ent_emb, fact_emb)
    print(json.dumps({"pages": len(state["pids"]), "entities": state["n_ent"], "facts": len(state["facts"]),
                      "synonym_edges": state["n_syn"], "edges": g.ecount()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["openie", "build"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B-FP8")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    if a.step == "openie":
        asyncio.run(do_openie(a))
    else:
        do_build(a)


if __name__ == "__main__":
    main()
