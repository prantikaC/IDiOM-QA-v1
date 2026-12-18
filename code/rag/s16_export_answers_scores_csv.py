"""Export the gold set with every system's answer, and with every system's judge score, as two CSVs (latest run only).

work/reports/gold_with_answers.csv : gold columns + one answer column per run (8 RAG systems x 4 readers, then the
                                     closed-book and gold-document references x 4 readers)
work/reports/gold_with_scores.csv  : gold columns + one score column per run (Gemma-4-31B-it: 2 fully correct,
                                     1 partly correct, 0 wrong; suffix * = the answer was a refusal), plus summary columns
No LLM is called. usage: python s16_export_answers_scores_csv.py
"""
import csv

import config as C
from common import load_questions, read_jsonl

LABELS = C.ROOT.parent / "www_submission/www_paper/stats/labels_added_items.csv"
RAG = ["naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision", "search_r1_text", "vrag_vision"]
REF = ["closedbook_text", "oracle_text", "oracle_vision"]
NAME = {"naive_text": "Naive_text", "naive_vision": "Naive_image", "hybrid_text": "ViDoRAG_text",
        "hybrid_vision": "ViDoRAG_image", "graph_text": "HippoRAG2_text", "graph_vision": "HippoRAG2_image",
        "search_r1_text": "SearchR1_text", "vrag_vision": "VRAGRL_image", "closedbook_text": "ClosedBook",
        "oracle_text": "GoldDocs_text", "oracle_vision": "GoldDocs_image"}
READ = [("2b", "2B"), ("4b", "4B"), ("9b", "9B"), ("27b-fp8", "27B")]
RUNS = [(s, m, f"{NAME[s]}_{l}") for s in RAG + REF for m, l in READ]

qs = {q["qid"]: q for q in load_questions("all")}
for r in csv.DictReader(open(LABELS, encoding="utf-8")):
    qs[r["qid"]]["answer_type"], qs[r["qid"]]["reasoning"] = r["info_need"], r["reasoning"]
ANS = {(s, m): {r["qid"]: r for r in read_jsonl(C.ANSWER_DIR / f"{s}_qwen3.5-{m}.jsonl")} for s, m, _ in RUNS}
JUD = {(s, m): {r["qid"]: r for r in read_jsonl(C.WORK / f"judge/{s}_qwen3.5-{m}.jsonl")} for s, m, _ in RUNS}
for k in ANS:
    assert len(ANS[k]) == len(JUD[k]) == len(qs), (k, len(ANS[k]), len(JUD[k]))

GOLD = ["qid", "batch", "question", "gold_answer", "answerable", "date_asked", "scope", "reasoning", "info_need",
        "gold_oms", "gold_pages"]


def gold_row(q):
    ev = q.get("evidence") or []
    return [q["qid"], q["batch"], q["question"], q["gold_answer"], q["answerable"], q["date_asked"],
            q["scope"] if q["answerable"] else "", q["reasoning"] if q["answerable"] else "", q["answer_type"],
            "; ".join(dict.fromkeys(e["om"] for e in ev)),
            "; ".join(f"{e['om']}#p{p}" for e in ev for p in e.get("pages") or [])]


def tier(n):
    return "very hard" if n <= 8 else "hard" if n <= 16 else "medium" if n <= 24 else "easy"


out = C.WORK / "reports"
with open(out / "gold_with_answers.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(GOLD + [c for _, _, c in RUNS])
    for i, q in qs.items():
        w.writerow(gold_row(q) + [ANS[s, m][i]["answer"] for s, m, _ in RUNS])

with open(out / "gold_with_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(GOLD + [c for _, _, c in RUNS] + ["RAG_runs_fully_correct_of_32", "tier",
                                                 "all_8_systems_correct_27B", "RAG_systems_fully_correct_27B_of_8"])
    for i, q in qs.items():
        sc = [f"{JUD[s, m][i]['correctness']}{'*' if JUD[s, m][i]['refused'] else ''}" for s, m, _ in RUNS]
        k32 = sum(JUD[s, m][i]["correctness"] == 2 for s in RAG for m, _ in READ)
        k8 = sum(JUD[s, "27b-fp8"][i]["correctness"] == 2 for s in RAG)
        w.writerow(gold_row(q) + sc + [k32, tier(k32), "yes" if k8 == 8 else "no", k8])

print("wrote", out / "gold_with_answers.csv", "and", out / "gold_with_scores.csv", f"({len(qs)} rows, {len(RUNS)} runs)")
