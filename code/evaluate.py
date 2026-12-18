"""Recompute the paper's answering and retrieval tables from the release files only.
usage (from the release root): python code/evaluate.py"""
import json, math, glob, csv
from pathlib import Path

QA = {q["qid"]: q for q in json.load(open("data/qa/idiom_qa_1.0.json", encoding="utf-8"))}
SYS = ["naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision",
       "search_r1_text", "vrag_vision", "closedbook_text", "oracle_text", "oracle_vision"]
READERS = ["2b", "4b", "9b", "27b"]


def load(s, r):
    return {x["qid"]: x for x in map(json.loads, open(f"results/answers/{s}__{r}.jsonl", encoding="utf-8"))}


print("Answering: % judged fully correct (Gemma judge); abstention P/R for the 27B reader")
print(f"{'system':16}" + "".join(f"{r:>7}" for r in READERS) + f"{'AbstP':>7}{'AbstR':>7}")
un = [q for q in QA if not QA[q]["answerable"]]
for s in SYS:
    acc = []
    for r in READERS:
        A = load(s, r); acc.append(100 * sum(a["judge"]["correctness"] == 2 for a in A.values()) / len(A))
    A = load(s, "27b"); ref = [q for q, a in A.items() if a["judge"]["refused"]]
    P = 100 * sum(not QA[q]["answerable"] for q in ref) / max(len(ref), 1)
    R = 100 * sum(A[q]["judge"]["refused"] for q in un) / len(un)
    print(f"{s:16}" + "".join(f"{x:7.1f}" for x in acc) + f"{P:7.0f}{R:7.0f}")

page_om = {}
for r in csv.DictReader(open("data/documents/documents.csv", encoding="utf-8")):
    for p in range(1, int(r["n_pages"]) + 1):
        page_om[f"{r['om']}#p{p}"] = r["om"]


def ndcg(ranked, gold, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in gold)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))


print("\nRetrieval (answerable items, %): OM R@1, OM R@10, Page R@10, All@10, OM nDCG@10, Latest@10")
for f in sorted(glob.glob("results/retrieval/*.jsonl")):
    m = {k: [] for k in ["R1", "R10", "P10", "All", "nDCG", "Latest"]}
    for r in map(json.loads, open(f, encoding="utf-8")):
        q = QA[r["qid"]]
        if not q["answerable"]:
            continue
        pids = r.get("pids") or []
        oms = []
        for p in pids:
            o = page_om.get(p)
            if o and o not in oms:
                oms.append(o)
        gom = {e["om"] for e in q["evidence"]}
        gpg = {f"{e['om']}#p{p}" for e in q["evidence"] for p in e["pages"]}
        dated = [e for e in q["evidence"] if e["issue_date"]]
        latest = max(dated, key=lambda e: e["issue_date"])["om"] if dated else None
        m["R1"].append(len(gom & set(oms[:1])) / len(gom)); m["R10"].append(len(gom & set(oms[:10])) / len(gom))
        if gpg: m["P10"].append(len(gpg & set(pids[:10])) / len(gpg))
        m["All"].append(float(gom <= set(oms[:10]))); m["nDCG"].append(ndcg(oms, gom))
        if latest and len(gom) > 1: m["Latest"].append(float(latest in oms[:10]))
    print(f"{Path(f).stem:24}" + "".join(f"{100 * sum(v) / len(v):7.1f}" for v in m.values()))
