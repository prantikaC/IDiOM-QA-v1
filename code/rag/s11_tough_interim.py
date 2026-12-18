"""Interim analysis (no LLM judge) of the 27B document-aware answers on the tough questions, against the v7 27B answers.

Tough set = the 73 questions of the original batch1a (v7: 0-4 of 32 runs correct) plus the 34 long-evidence
questions (gold on > 4 pages), 88 in all. New answers: work/answers/ (current run), else the 20-page answers
archived at 20:38 (work/old/budget_split_2026-12-16/answers/), each tagged with its page budget.
Proxies only: keyfact recall = share of the gold's numbers (amounts, dates, ages, ref nos) found in the answer
(same definition as scripts/analyse_rag_results_v7.py), all gold pages / OMs shown, refusal by phrase match.
Both v7 and new answers are scored against the CURRENT gold (12 golds were edited 2026-12-16).
Writes work/reports/qwen3.5-27b-fp8/tough_interim/{per_answer.csv, summary.md}.
"""
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path

import config as C
from common import read_jsonl

TAG = "qwen3.5-27b-fp8"
SYSTEMS = ["naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision",
           "search_r1_text", "vrag_vision"]
V7 = C.ROOT.parent / "data/eval/v5_www/IDiOM-QA_validation_v7"
V7ANS = V7 / "idiom_share4_final_results/work/answers"
V7JUD = V7 / "idiom_share4_final_results/work/judge"
ARCH = C.WORK / "old/budget_split_2026-12-16/answers"
OUT = C.ROOT / "work/reports" / TAG / "tough_interim"
REFUSAL = re.compile(r"cannot be found|can ?not be (?:determined|answered)|not (?:available|found|contain|mention|specif)"
                     r"|no (?:information|mention|details?)|does not (?:contain|provide|specify|mention|state)", re.I)
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


MON = {m: i for i, ms in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
       for m in (ms,)}
MRX = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_RX = [  # (regex, order of day / month / year groups)
    (re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b"), "dmy"),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?[\s-]+" + MRX + r"[\s,.-]+(\d{4})\b", re.I), "dMy"),
    (re.compile(r"\b" + MRX + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.I), "Mdy"),
]


def split_facts(t):
    """Dates in any common format -> 'YYYY-MM-DD'; other numbers (amounts, counts, ages, reference numbers) normalised."""
    t = t or ""
    dates = set()
    for rx, order in DATE_RX:
        def sub(m):
            g = dict(zip(order, m.groups()))
            mon = int(g["m"]) if "m" in g else MON[g["M"][:3].lower()]
            if not (1 <= mon <= 12 and 1 <= int(g["d"]) <= 31):
                return m.group(0)
            dates.add(f"{g['y']}-{mon:02d}-{int(g['d']):02d}")
            return " "
        t = rx.sub(sub, t)
    nums = {(x.replace(",", "").rstrip(".").lstrip("0") or "0") for x in NUM.findall(t) if x.replace(",", "").rstrip(".")}
    return dates, nums


def keyfacts(t):
    d, n = split_facts(t)
    return d | n


def kf_recall(gold, ans):
    g = keyfacts(gold)
    return (len(g & keyfacts(ans)) / len(g)) if g else None


def lit(x):
    import ast
    return ast.literal_eval(x) if isinstance(x, str) else (x or [])


def main():
    qs = {}
    for f in sorted(C.BATCH_DIR.glob("batch*.jsonl")):
        for q in read_jsonl(f):
            q["batch"] = f.stem.split("_")[0]
            qs[q["qid"]] = q
    orig1a = [json.loads(l)["qid"] for l in open(C.WORK / "old/budget_split_2026-12-16/rag_batches/batch1a_core.jsonl")]
    long = [q for q in qs if qs[q]["batch"] == C.LONG_BATCH]
    tough = list(dict.fromkeys(orig1a + long))
    rows = []
    for s in SYSTEMS:
        cur = {r["qid"]: r for r in read_jsonl(C.ANSWER_DIR / f"{s}_{TAG}.jsonl")} if (C.ANSWER_DIR / f"{s}_{TAG}.jsonl").exists() else {}
        arc = {r["qid"]: r for r in read_jsonl(ARCH / f"{s}_{TAG}.jsonl")} if (ARCH / f"{s}_{TAG}.jsonl").exists() else {}
        v7a = {r["qid"]: r for r in read_jsonl(V7ANS / f"{s}_{TAG}.jsonl")}
        v7j = {r["qid"]: r for r in read_jsonl(V7JUD / f"{s}_{TAG}.jsonl")}
        for qid in tough:
            q = qs[qid]
            gp = {f"{e['om']}#p{p}" for e in q.get("evidence") or [] for p in e.get("pages") or []}
            go = {e["om"] for e in q.get("evidence") or []}
            a = cur.get(qid) or arc.get(qid)
            if a and a.get("error"):
                a = None
            v = v7a.get(qid)
            r = dict(qid=qid, system=s, group=("long" if qid in long else "") + ("+" if qid in long and qid in orig1a else "") +
                     ("1a" if qid in orig1a else ""), answerable=q.get("answerable", True), n_gold_pages=len(gp),
                     question=q["question"], gold=q["gold_answer"], type=q.get("type", ""), answer_type=q.get("answer_type", ""),
                     scope=q.get("scope", ""), reasoning=q.get("reasoning", ""), n_gold_oms=len(go), date_asked=q.get("date_asked", ""))
            for pre, x in (("new", a), ("v7", v)):
                if not x:
                    r[f"{pre}_have"] = False
                    continue
                pids = lit(x.get("pids"))
                r[f"{pre}_have"] = True
                r[f"{pre}_answer"] = x.get("answer") or ""
                r[f"{pre}_pages"] = len(pids)
                r[f"{pre}_all_gold_pages"] = bool(gp) and gp <= set(pids)
                r[f"{pre}_all_gold_oms"] = bool(go) and go <= {p.split("#")[0] for p in pids}
                r[f"{pre}_refused"] = bool(REFUSAL.search(x.get("answer") or ""))
                r[f"{pre}_kf"] = kf_recall(q["gold_answer"], x.get("answer"))
                gd, gn = split_facts(q["gold_answer"]); ad, an = split_facts(x.get("answer"))
                r[f"{pre}_missing_dates"] = " ".join(sorted(gd - ad))
                r[f"{pre}_missing_numbers"] = " ".join(sorted(gn - an))
                u = x.get("usage") or {}
                u = lit(u) if isinstance(u, str) else u
                r[f"{pre}_cut_off"] = (u.get("finish_reason") == "length") if isinstance(u, dict) else False
                r[f"{pre}_any_gold_om"] = bool(go & {p.split("#")[0] for p in pids})
            if a:
                r["new_budget"] = a.get("page_budget") or (20 if s not in ("search_r1_text", "vrag_vision") else
                                                           ("agent6" if s == "search_r1_text" else ("20img" if qid in long else "10img")))
            r["v7_judge"] = v7j[qid]["correctness"] if qid in v7j else ""
            rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "per_answer.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)

    def m(v):
        v = [x for x in v if x is not None]
        return f"{100 * sum(v) / len(v):.0f}" if v else "-"

    def block(title, sel):
        L = [f"### {title}", "",
             "| system | n (both) | all gold pages shown v7 → new | refused (answerable) v7 → new | keyfact recall v7 → new | full keyfacts v7 → new | v7 judge correct |",
             "|---|---|---|---|---|---|---|"]
        tot = defaultdict(list)
        for s in SYSTEMS:
            rs = [r for r in rows if r["system"] == s and sel(r) and r.get("new_have") and r.get("v7_have")]
            ans = [r for r in rs if r["answerable"]]
            kfr = [r for r in ans if r.get("new_kf") is not None and r.get("v7_kf") is not None]
            if not rs:
                L.append(f"| {s} | 0 | | | | | |"); continue
            L.append(f"| {s} | {len(rs)} | {m([r['v7_all_gold_pages'] for r in ans])} → {m([r['new_all_gold_pages'] for r in ans])} "
                     f"| {m([r['v7_refused'] for r in ans])} → {m([r['new_refused'] for r in ans])} "
                     f"| {m([r['v7_kf'] for r in kfr])} → {m([r['new_kf'] for r in kfr])} "
                     f"| {m([r['v7_kf'] == 1 for r in kfr])} → {m([r['new_kf'] == 1 for r in kfr])} "
                     f"| {m([r['v7_judge'] == 2 for r in ans])} |")
        return L + [""]

    md = [f"# Tough questions, 27B, interim (no judge)", "",
          "Percentages over answerable questions where both a v7 and a new answer exist. keyfact = gold numbers found in the answer.", ""]
    md += block("Original batch1a (73; v7 0-4 of 32 correct)", lambda r: "1a" in r["group"])
    md += block("Long-evidence (34; gold > 4 pages)", lambda r: "long" in r["group"])
    open(OUT / "summary.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
