"""Per-batch report while the run is going (no LLM judge; the Gemma judge runs on the A100 later).

For one reader model, for every batch file in rag_batches/, writes work/reports/<model-tag>/<batch>/:
  answers.csv   one row per question: v7 difficulty, question, gold, gold pages, then for each of the 8 systems its
                answer and two flags (all gold pages shown to the reader; refused)
  summary.csv / summary.md   per system: answered/expected, errors, cut off, refusal rate on unanswerable questions,
                false-refusal rate on answerable ones, gold-page recall in the pages shown, share of cited pages that
                are gold pages, share of gold numbers/dates that appear in the answer (a rough proxy, not a judge)
and work/reports/<model-tag>/PROGRESS.md (all batches, complete or partial). A batch is complete when all 8
systems have a non-error row for every question. Safe to rerun at any time; files are rewritten.
usage: python s10_batch_report.py --model Qwen/Qwen3.5-27B-FP8 [--quiet]
"""
import argparse, csv, json, re, time
from pathlib import Path

import config as C
from common import batch_files, read_jsonl

SYSTEMS = [("naive", "text"), ("naive", "vision"), ("hybrid", "text"), ("hybrid", "vision"),
           ("graph", "text"), ("graph", "vision"), ("search_r1", "text"), ("vrag", "vision")]
REFUSAL = re.compile(r"cannot be found|can ?not be (?:determined|answered)|not (?:available|found|contain|mention|specif)"
                     r"|no (?:information|mention|details?)|does not (?:contain|provide|specify|mention|state)", re.I)
V7 = C.ROOT.parent / "data/eval/v5_www/IDiOM-QA_validation_v7/analysis_2026-12-16/results/v1_results_rag_scores.csv"


def tag_of(model):
    return model.split("/")[-1].lower()


def gold_pids(q):
    return {f"{e['om']}#p{p}" for e in q.get("evidence") or [] for p in e.get("pages") or []}


def nums(s):
    s = re.sub(r"(?<=\d),(?=\d)", "", s or "")
    return {n for n in re.findall(r"\d+(?:\.\d+)?", s) if len(n.replace(".", "")) >= 2}


def pct(a, b):
    return "" if not b else f"{100 * a / b:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tag = tag_of(a.model)
    out_root = C.ROOT / "work/reports" / tag
    v7 = {r["qid"]: r["runs_correct_of_32"] for r in csv.DictReader(open(V7, encoding="utf-8"))} if V7.exists() else {}
    ans = {}
    for s, m in SYSTEMS:
        f = C.ANSWER_DIR / f"{s}_{m}_{tag}.jsonl"
        ans[(s, m)] = {r["qid"]: r for r in read_jsonl(f)} if f.exists() else {}
    progress = [f"# Progress: {a.model}  (updated {time.strftime('%Y-%m-%d %H:%M:%S')})", "",
                "| batch | questions | status | answered (of questions × 8) |", "|---|---|---|---|"]
    for bf in batch_files("all"):
        b = bf.stem
        qs = list(read_jsonl(bf))
        got = sum(1 for k in ans for q in qs if q["qid"] in ans[k] and not ans[k][q["qid"]].get("error"))
        if got == 0:
            progress.append(f"| {b} | {len(qs)} | not started | 0 |"); continue
        complete = got == len(qs) * len(SYSTEMS)
        progress.append(f"| {b} | {len(qs)} | {'**complete**' if complete else 'running'} | {got} / {len(qs) * len(SYSTEMS)} |")
        d = out_root / b; d.mkdir(parents=True, exist_ok=True)
        # answers.csv
        head = ["qid", "v7_runs_correct_of_32", "answerable", "date_asked", "question", "gold_answer", "gold_pages"]
        for s, m in SYSTEMS:
            head += [f"answer__{s}_{m}", f"allgold__{s}_{m}", f"refused__{s}_{m}"]
        rows, stats = [], {k: dict(n=0, err=0, cut=0, ref_u=0, n_u=0, ref_a=0, n_a=0, gp=0, gp_all=0, n_gp=0,
                                   cite=0, cite_gold=0, num=0, num_hit=0) for k in SYSTEMS}
        for q in qs:
            g = gold_pids(q); ua = not q.get("answerable", True)
            row = [q["qid"], v7.get(q["qid"], ""), "no" if ua else "yes", q["date_asked"], q["question"],
                   q["gold_answer"], " | ".join(sorted(g))]
            for k in SYSTEMS:
                r = ans[k].get(q["qid"]); st = stats[k]
                if not r:
                    row += ["", "", ""]; continue
                if r.get("error"):
                    st["err"] += 1; row += [f"ERROR {str(r['error'])[:200]}", "", ""]; continue
                st["n"] += 1
                text = r.get("answer") or ""
                if ((r.get("usage") or {}).get("finish_reason")) == "length":
                    st["cut"] += 1
                refused = bool(REFUSAL.search(text))
                shown = set(r.get("pids") or [])
                allg = bool(g) and g <= shown
                if ua:
                    st["n_u"] += 1; st["ref_u"] += refused
                else:
                    st["n_a"] += 1; st["ref_a"] += refused
                    if g:
                        st["n_gp"] += 1; st["gp"] += len(g & shown) / len(g); st["gp_all"] += allg
                    gn = nums(q["gold_answer"])
                    st["num"] += len(gn); st["num_hit"] += len(gn & nums(text))
                    for e in r.get("evidence") or []:
                        if e.get("pid"):
                            st["cite"] += 1; st["cite_gold"] += e["pid"] in g
                row += [text, "yes" if allg else ("" if ua else "no"), "yes" if refused else "no"]
            rows.append(row)
        with open(d / "answers.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(head); w.writerows(rows)
        sh = ["system", "answered", "errors", "cut_off", "unanswerable_refused_%", "answerable_refused_%",
              "gold_page_recall_%", "all_gold_pages_shown_%", "cited_pages_gold_%", "gold_numbers_in_answer_%"]
        srows = []
        for (s, m), st in stats.items():
            srows.append([f"{s}_{m}", f"{st['n']}/{len(qs)}", st["err"], st["cut"], pct(st["ref_u"], st["n_u"]),
                          pct(st["ref_a"], st["n_a"]), pct(st["gp"], st["n_gp"]), pct(st["gp_all"], st["n_gp"]),
                          pct(st["cite_gold"], st["cite"]), pct(st["num_hit"], st["num"])])
        with open(d / "summary.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh); w.writerow(sh); w.writerows(srows)
        nu = sum(1 for q in qs if not q.get("answerable", True))
        md = [f"# {b}: {a.model}  ({'complete' if complete else 'partial'}; {len(qs)} questions, {nu} unanswerable)", "",
              "No LLM judge: refusal is a phrase match; gold numbers is the share of numbers/dates of the gold that "
              "appear in the answer (a rough proxy). The judge runs later on the A100.", "",
              "| " + " | ".join(sh) + " |", "|" + "---|" * len(sh)] + ["| " + " | ".join(map(str, r)) + " |" for r in srows]
        (d / "summary.md").write_text("\n".join(md) + "\n")
        if not a.quiet and complete:
            print("\n".join(md))
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "PROGRESS.md").write_text("\n".join(progress) + "\n")
    if not a.quiet:
        print("\n".join(progress))


if __name__ == "__main__":
    main()
