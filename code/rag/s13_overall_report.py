"""Whole-run report for one reader model, pooled over every batch (no LLM judge; the Gemma judge runs on the A100).

Same proxy metrics as s10_batch_report.py, pooled over all questions, plus a stricter proxy from s11:
  all_key_facts_%  = answerable questions whose gold dates (format-normalised) and numbers all appear in the answer,
                     over answerable questions whose gold has at least one date or number.
Writes work/reports/<model-tag>/overall/{overall.md, overall.csv, by_batch.csv}. Read-only on answers.
usage: python s13_overall_report.py --model Qwen/Qwen3.5-27B-FP8
"""
import argparse, csv

import config as C
from common import batch_files, read_jsonl
from s10_batch_report import SYSTEMS, REFUSAL, gold_pids, nums, pct, tag_of
from s11_tough_interim import keyfacts

COLS = ["system", "answered", "errors", "cut_off", "unanswerable_refused_%", "answerable_refused_%",
        "gold_page_recall_%", "all_gold_pages_shown_%", "cited_pages_gold_%", "gold_numbers_in_answer_%",
        "all_key_facts_%"]


def new():
    return dict(n=0, err=0, cut=0, ref_u=0, n_u=0, ref_a=0, n_a=0, gp=0, gp_all=0, n_gp=0, cite=0, cite_gold=0,
                num=0, num_hit=0, kf_n=0, kf_all=0)


def add(st, q, r):
    if r.get("error"):
        st["err"] += 1; return
    st["n"] += 1
    text = r.get("answer") or ""
    st["cut"] += ((r.get("usage") or {}).get("finish_reason")) == "length"
    refused = bool(REFUSAL.search(text))
    if not q.get("answerable", True):
        st["n_u"] += 1; st["ref_u"] += refused; return
    g = gold_pids(q); shown = set(r.get("pids") or [])
    st["n_a"] += 1; st["ref_a"] += refused
    if g:
        st["n_gp"] += 1; st["gp"] += len(g & shown) / len(g); st["gp_all"] += g <= shown
    gn = nums(q["gold_answer"]); st["num"] += len(gn); st["num_hit"] += len(gn & nums(text))
    for e in r.get("evidence") or []:
        if e.get("pid"):
            st["cite"] += 1; st["cite_gold"] += e["pid"] in g
    kf = keyfacts(q["gold_answer"])
    if kf:
        st["kf_n"] += 1; st["kf_all"] += kf <= keyfacts(text)


def row(name, st, total):
    return [name, f"{st['n']}/{total}", st["err"], st["cut"], pct(st["ref_u"], st["n_u"]), pct(st["ref_a"], st["n_a"]),
            pct(st["gp"], st["n_gp"]), pct(st["gp_all"], st["n_gp"]), pct(st["cite_gold"], st["cite"]),
            pct(st["num_hit"], st["num"]), pct(st["kf_all"], st["kf_n"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    tag = tag_of(a.model)
    ans = {}
    for s, m in SYSTEMS:
        f = C.ANSWER_DIR / f"{s}_{m}_{tag}.jsonl"
        ans[f"{s}_{m}"] = {r["qid"]: r for r in read_jsonl(f)} if f.exists() else {}
    qs = []
    for bf in batch_files("all"):
        for q in read_jsonl(bf):
            q["_batch"] = bf.stem; qs.append(q)
    tot, byb = {k: new() for k in ans}, {}
    for q in qs:
        for k in ans:
            r = ans[k].get(q["qid"])
            if r:
                add(tot[k], q, r); add(byb.setdefault((q["_batch"], k), new()), q, r)
    out = C.ROOT / "work/reports" / tag / "overall"; out.mkdir(parents=True, exist_ok=True)
    rows = [row(k, tot[k], len(qs)) for k in ans]
    with open(out / "overall.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(COLS); w.writerows(rows)
    with open(out / "by_batch.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["batch"] + COLS)
        for (b, k), st in byb.items():
            w.writerow([b] + row(k, st, sum(1 for q in qs if q["_batch"] == b)))
    nu = sum(1 for q in qs if not q.get("answerable", True))
    nkf = sum(1 for q in qs if q.get("answerable", True) and keyfacts(q["gold_answer"]))
    md = [f"# All batches: {a.model} ({len(qs)} questions, {len(qs) - nu} answerable, {nu} unanswerable)", "",
          "No LLM judge. Refusal = phrase match. gold_numbers = share of gold numbers found in the answer. "
          f"all_key_facts = every gold date and number present ({nkf} answerable questions have at least one).", "",
          "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    (out / "overall.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
