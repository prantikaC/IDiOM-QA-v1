"""Step 8: evidence-retrieval metrics for every retrieval run and every system's pages read.

Gold: evidence OMs per question (OM level) and the pages their evidence spans fall on (page level).
Only answerable questions are scored (unanswerable ones have no gold evidence to retrieve).

Ranked runs (work/retrieval/{colqwen,bm25,bge_m3}.jsonl, graph_<model>.jsonl) and every answer file:
    OM_R / Page_R / OM_All (every gold OM) / Latest (latest-dated gold OM, multi-OM questions) at k = 1, 5, 10,
    OM_nDCG@10, Page_nDCG@10. Answer files store the ranked pages given to the reader (pids, in order), so
    R@1 / R@5 are computed per system; they also get the same metrics on the whole set read ("@read") and
    citation quality of the reader's printed evidence: cite_any, cite_OM_precision / cite_OM_recall (cited
    documents resolved to OMs vs gold OMs), cites_latest (multi-OM questions: the latest gold OM is cited),
    printed_om (an OM reference was printed), printed_date_correct (printed issue date == the OM's issue date,
    OMs with a known date only), paragraph_found_0.8 (printed paragraph found on the page OCR at >= 80%).
Writes work/eval_retrieval.csv and prints a table.
"""
import csv
import math
from collections import defaultdict

import config as C
from common import load_pages, load_questions, read_jsonl


def ndcg(ranked, gold, k):
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0.0


def om_order(pids, page_om):
    seen = []
    for p in pids:
        o = page_om.get(p)
        if o and o not in seen:
            seen.append(o)
    return seen


def score(rows, gold, page_om, ks=(1, 5, 10), read=False):
    """Ranked metrics at each k in ks, on the page order the run stored (for answer files: the order the pages
    were given to the reader, i.e. retrieval rank for naive/graph, ViDoRAG's union order for hybrid, retrieval
    order for the agents). With read=True also the same metrics on the whole set read ("@read") and the
    citation metrics of the answer's evidence."""
    agg = defaultdict(list)
    for r in rows:
        g = gold.get(r["qid"])
        if not g:
            continue
        pids = r.get("pids") or []
        oms = om_order(pids, page_om)
        gom, gpg, latest = g["oms"], g["pages"], g["latest"]
        cuts = [(str(k), k) for k in ks] + ([("read", len(pids))] if read else [])
        for suf, k in cuts:
            topo, topp = oms[:k], pids[:k]
            agg[f"OM_R@{suf}"].append(len(gom & set(topo)) / len(gom))
            if gpg:
                agg[f"Page_R@{suf}"].append(len(gpg & set(topp)) / len(gpg))
            agg[f"OM_All@{suf}"].append(float(gom <= set(topo)))
            if latest and len(gom) > 1:
                agg[f"Latest@{suf}"].append(float(latest in topo))
        agg["OM_nDCG@10"].append(ndcg(oms, gom, 10))
        if gpg:
            agg["Page_nDCG@10"].append(ndcg(pids, gpg, 10))
        if not read:
            continue
        agg["pages_read"].append(len(pids))
        ev = r.get("evidence")
        if ev is None:
            continue
        # citation quality: the reader's printed citations, resolved to the pages it was shown
        cited = {e.get("doc_om") for e in ev if e.get("doc_om")}
        agg["cite_any"].append(float(bool(cited)))
        if cited:
            agg["cite_OM_precision"].append(len(cited & gom) / len(cited))
        agg["cite_OM_recall"].append(len(cited & gom) / len(gom))
        if latest and len(gom) > 1:            # supersession: does the answer rest on the latest gold OM?
            agg["cites_latest"].append(float(latest in cited))
        for e in ev:
            if e.get("doc_om") is None:
                continue
            agg["printed_om"].append(float(bool((e.get("om") or "").strip())))
            if "paragraph_in_ocr" in e:
                agg["paragraph_found_0.8"].append(float(e["paragraph_in_ocr"] >= 0.8))
            if e.get("date_match") is not None:  # page's OM has an issue date
                agg["printed_date_correct"].append(float(e["date_match"]))
    return {k: sum(v) / len(v) for k, v in agg.items()} | {"n": len({r['qid'] for r in rows if r['qid'] in gold})}


def main():
    pages = load_pages()
    page_om = {p["pid"]: p["om"] for p in pages}
    gold, batch = {}, {}
    for q in load_questions("all"):
        batch[q["qid"]] = q["batch"]
        if not q["answerable"]:
            continue
        ev = q["evidence"]
        gpages = {f"{e['om']}#p{n}" for e in ev for n in e["pages"]}
        dated = [e for e in ev if e["issue_date"]]
        latest = max(dated, key=lambda e: e["issue_date"])["om"] if dated else None
        gold[q["qid"]] = {"oms": {e["om"] for e in ev}, "pages": gpages, "latest": latest}

    out = []
    for f in sorted(C.RETRIEVAL_DIR.glob("*.jsonl")):
        rows = read_jsonl(f)
        if f.stem == "vidorag_hybrid":
            out.append({"run": "retrieval:" + f.stem, **score(rows, gold, page_om, read=True)})
        else:
            out.append({"run": "retrieval:" + f.stem, **score(rows, gold, page_om)})
    for f in sorted(C.ANSWER_DIR.glob("*.jsonl")):
        rows = [r for r in read_jsonl(f) if "answer" in r]
        out.append({"run": "read:" + f.stem, **score(rows, gold, page_om, read=True)})

    cols = ["run", "n"] + sorted({k for r in out for k in r} - {"run", "n"})
    with open(C.WORK / "eval_retrieval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in out:
        print(r["run"].ljust(45), " ".join(f"{k}={r[k]:.3f}" for k in cols[2:] if k in r and isinstance(r[k], float)))


if __name__ == "__main__":
    main()
