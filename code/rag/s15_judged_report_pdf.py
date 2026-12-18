"""Visual PDF report of the latest run (judged by Gemma-4-31B-it), for the authors. No comparison with earlier runs.

Reads work/judge/*.jsonl, work/answers/*.jsonl, work/eval_retrieval.csv and the question batches (reasoning labels of the 21
added items from ../www_submission/www_paper/stats/labels_added_items.csv). No LLM is called.
Writes work/reports/judged_report_latest.pdf.

Failure reason per hard question (27B, six single-pass systems; majority rule, checked in this order):
  gold-docs-fail  : the 27B is not fully correct even with the gold documents (text and image) -> very hard or gold to check
  refused         : most single-pass answers refuse although the question is answerable
  retrieval-miss  : most single-pass runs were not shown every gold OM, and gold documents fix it
  reading         : every gold OM was shown in most runs, gold documents fix it, answers still wrong or partial
  wrong-answer    : (unanswerable) most systems give a substantive answer instead of refusing
usage: python s15_judged_report_pdf.py
"""
import csv
import textwrap
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

import config as C
from common import load_questions, read_jsonl

OUT = C.WORK / "reports/judged_report_latest.pdf"
LABELS = C.ROOT.parent / "www_submission/www_paper/stats/labels_added_items.csv"
INK, MUTED, GRID = "#191919", "#666666", "#EEF0F2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                          "#008a17", "#6a4ce2", "#ec4647")
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#D0D4D9", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})

RAG = ["naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision", "search_r1_text", "vrag_vision"]
SINGLE = RAG[:6]
REF = ["oracle_text", "oracle_vision", "closedbook_text"]
NAME = {"naive_text": "Naive (text)", "naive_vision": "Naive (image)", "hybrid_text": "ViDoRAG (text)",
        "hybrid_vision": "ViDoRAG (image)", "graph_text": "HippoRAG 2 (text)", "graph_vision": "HippoRAG 2 (image)",
        "search_r1_text": "Search-R1 (text)", "vrag_vision": "VRAG-RL (image)", "oracle_text": "Gold docs (text)",
        "oracle_vision": "Gold docs (image)", "closedbook_text": "Closed-book"}
READ = [("2b", "2B"), ("4b", "4B"), ("9b", "9B"), ("27b-fp8", "27B")]
STAMP = time.strftime("%d %b %Y, %H:%M")

# ---------------------------------------------------------------- data
qs = {q["qid"]: q for q in load_questions("all")}
for r in csv.DictReader(open(LABELS, encoding="utf-8")):
    qs[r["qid"]]["answer_type"], qs[r["qid"]]["reasoning"] = r["info_need"], r["reasoning"]
for q in qs.values():
    q["gold_oms"] = {e["om"] for e in q.get("evidence") or []}
J = {(s, m): {j["qid"]: j for j in read_jsonl(C.WORK / f"judge/{s}_qwen3.5-{m}.jsonl")} for s in RAG + REF for m, _ in READ}
A27 = {s: {r["qid"]: r for r in read_jsonl(C.ANSWER_DIR / f"{s}_qwen3.5-27b-fp8.jsonl")} for s in RAG}
ER = {r["run"]: r for r in csv.DictReader(open(C.WORK / "eval_retrieval.csv", encoding="utf-8"))}
ALL, ANS = list(qs), [i for i in qs if qs[i]["answerable"]]
UNANS = [i for i in qs if not qs[i]["answerable"]]


def acc(s, m, ids):
    return 100 * sum(J[s, m][i]["correctness"] == 2 for i in ids) / len(ids) if ids else float("nan")


KCOR = {i: sum(J[s, m][i]["correctness"] == 2 for s in RAG for m, _ in READ) for i in qs}   # of 32 RAG runs


def shown_all(s, i):
    oms = {p.split("#")[0] for p in A27[s][i].get("pids") or []}
    return qs[i]["gold_oms"] <= oms


def reason(i):
    q = qs[i]
    if not q["answerable"]:
        return "wrong-answer"
    if J["oracle_text", "27b-fp8"][i]["correctness"] < 2 and J["oracle_vision", "27b-fp8"][i]["correctness"] < 2:
        return "gold-docs-fail"
    if sum(J[s, "27b-fp8"][i]["refused"] for s in SINGLE) >= 4:
        return "refused"
    if sum(shown_all(s, i) for s in SINGLE) < 4:
        return "retrieval-miss"
    return "reading"


RLAB = {"reading": "Reading / combining: gold OMs shown, answer wrong or partial",
        "retrieval-miss": "Retrieval miss: a gold OM not shown; gold docs fix it",
        "refused": "Refused although answerable",
        "gold-docs-fail": "Wrong even with gold documents (very hard, or check gold)",
        "wrong-answer": "Unanswerable, but systems gave an answer"}
RCOL = {"reading": ORANGE, "retrieval-miss": BLUE, "refused": YELLOW, "gold-docs-fail": RED, "wrong-answer": VIOLET}
GROUPS = [("Single-doc.", lambda q: q["answerable"] and q["scope"] == "Single-document"),
          ("Multi-doc.", lambda q: q["answerable"] and q["scope"] == "Multi-document"),
          (">4 evidence pp.", lambda q: q["answerable"] and q["batch"] == "batch0long"),
          ("Direct lookup", lambda q: q["answerable"] and q["reasoning"] == "Direct Lookup"),
          ("Temporal", lambda q: q["answerable"] and q["reasoning"] == "Temporal"),
          ("Enumerative", lambda q: q["answerable"] and q["reasoning"] == "Enumerative"),
          ("Cross-ref.", lambda q: q["answerable"] and q["reasoning"] == "Cross-reference"),
          ("Comparative", lambda q: q["answerable"] and q["reasoning"] == "Comparative"),
          ("Cond. selection", lambda q: q["answerable"] and q["reasoning"] == "Conditional selection"),
          ("Inferential", lambda q: q["answerable"] and q["reasoning"] == "Inferential"),
          ("Unanswerable", lambda q: not q["answerable"])]
GIDS = [[i for i, q in qs.items() if f(q)] for _, f in GROUPS]


# ---------------------------------------------------------------- drawing helpers
def page(title, sub=""):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.955, title, fontsize=16, weight="bold", color=INK)
    if sub:
        fig.text(0.04, 0.938, sub, fontsize=9.5, color=MUTED, va="top")
    fig.text(0.96, 0.02, f"IDiOM-QA latest run · judge Gemma-4-31B-it · {STAMP}", fontsize=7, color=MUTED, ha="right")
    return fig


def heat(ax, M, rows, cols, title, fmt="{:.0f}", vmax=100, split=None):
    ax.imshow(M, cmap=RAMP, vmin=0, vmax=vmax, aspect="auto")
    for r, row in enumerate(M):
        for c, v in enumerate(row):
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v >= 0.6 * vmax else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=8)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8.5)
    ax.set_xticks([x - .5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - .5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    for y in split or []:
        ax.axhline(y, color="white", lw=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10.5, loc="left", color=INK, pad=28)


def tile(fig, x, y, big, small, color=INK):
    fig.text(x, y, big, fontsize=24, weight="bold", color=color)
    fig.text(x, y - 0.035, small, fontsize=8.5, color=MUTED, wrap=True)


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)


def wrap(s, w, n=99):
    L = textwrap.wrap(s or "", w)
    if len(L) > n:
        L = L[:n]; L[-1] = L[-1][:w - 1] + "…"
    return "\n".join(L) or "-"


# ---------------------------------------------------------------- report
with PdfPages(OUT) as pdf:
    # 1. overview
    fig = page("IDiOM-QA: judged results of the latest run",
               "552 questions (504 answerable, 48 unanswerable) · 8 RAG systems × 4 Qwen3.5 readers, plus closed-book and "
               "gold-document references\n · accuracy = % of answers the judge rates fully correct")
    best = max(acc(s, "27b-fp8", ALL) for s in RAG)
    tile(fig, 0.04, 0.83, f"{best:.1f}%", "best RAG accuracy\n(HippoRAG 2, OCR text, 27B)", BLUE)
    tile(fig, 0.24, 0.83, f"{acc('oracle_text', '27b-fp8', ALL):.1f}%", "27B with the gold documents\n(upper reference)")
    tile(fig, 0.44, 0.83, f"{acc('closedbook_text', '27b-fp8', ALL):.1f}%", "27B with no documents\n(closed-book)")
    tile(fig, 0.64, 0.83, f"{sum(KCOR[i] <= 8 for i in qs)}", "questions that at most 8 of the\n32 RAG runs answer correctly", RED)
    tile(fig, 0.84, 0.83, f"{sum(KCOR[i] == 0 for i in qs)}", "questions no RAG run\nanswers correctly", RED)
    ax = fig.add_axes([0.17, 0.08, 0.36, 0.62])
    rows = RAG + REF
    heat(ax, [[acc(s, m, ALL) for m, _ in READ] for s in rows], [NAME[s] for s in rows], [l for _, l in READ],
         "Accuracy (%) on all 552 questions, by reader size", split=[7.5])
    ax2 = fig.add_axes([0.62, 0.10, 0.34, 0.55])
    for s, col in [("graph_text", BLUE), ("naive_vision", AQUA), ("search_r1_text", ORANGE), ("vrag_vision", YELLOW),
                   ("oracle_text", INK)]:
        ys = [acc(s, m, ALL) for m, _ in READ]
        ax2.plot(range(4), ys, marker="o", color=col, lw=2, ms=5, ls="--" if s == "oracle_text" else "-")
        ax2.text(3.08, ys[-1] + {"graph_text": 1.5, "naive_vision": -1.5}.get(s, 0), NAME[s], fontsize=7.5, va="center", color=INK)
    ax2.set_xticks(range(4)); ax2.set_xticklabels([l for _, l in READ]); ax2.set_xlim(-0.2, 4.2); ax2.set_ylim(0, 100)
    ax2.set_ylabel("accuracy (%)"); clean(ax2)
    ax2.set_title("Accuracy grows with reader size (selected systems)", fontsize=10.5, loc="left")
    pdf.savefig(fig); plt.close(fig)

    # 2. retrieval
    fig = page("Retrieval", "Answerable items (504). OM-level cut-offs count distinct notices in rank order; page-level cut-offs count pages.")
    RUNS = [("retrieval:bm25", "BM25 (OCR text)"), ("retrieval:bge_m3", "BGE-M3 (OCR text)"),
            ("retrieval:colqwen", "ColQwen2.5 (image)"), ("retrieval:vidorag_hybrid", "ViDoRAG hybrid"),
            ("retrieval:graph_qwen3.5-27b-fp8", "HippoRAG 2 (27B)")]
    ax = fig.add_axes([0.06, 0.52, 0.42, 0.33])
    w = 0.26
    for k, (cut, col) in enumerate([("@1", "#9dc8f7"), ("@5", "#338ced"), ("@10", "#0f4a96")]):
        v = [100 * float(ER[r][f"OM_R{cut}"]) for r, _ in RUNS]
        ax.bar([x + (k - 1) * w for x in range(len(RUNS))], v, w * 0.92, color=col, label=f"OM Recall{cut}")
        for x, y in enumerate(v):
            ax.text(x + (k - 1) * w, y + 1, f"{y:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(RUNS))); ax.set_xticklabels([l.replace(" (", "\n(") for _, l in RUNS], fontsize=7.5)
    ax.set_ylim(0, 122); ax.set_ylabel("%"); clean(ax); ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    ax.set_title("Gold notices found at rank 1, 5 and 10", fontsize=10.5, loc="left")
    cols = ["OM\nR@1", "OM\nR@5", "OM\nR@10", "Page\nR@10", "All OMs\n@10", "OM\nnDCG@10", "Latest\n@1", "Latest\n@10"]
    keys = ["OM_R@1", "OM_R@5", "OM_R@10", "Page_R@10", "OM_All@10", "OM_nDCG@10", "Latest@1", "Latest@10"]
    axt = fig.add_axes([0.62, 0.52, 0.36, 0.33]); axt.axis("off")
    tb = axt.table(cellText=[[f"{100 * float(ER[r][k]):.1f}" for k in keys] for r, _ in RUNS],
                   rowLabels=[l for _, l in RUNS], colLabels=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#D0D4D9")
        if r == 0: cell.set_facecolor("#F3F5F7"); cell.set_height(cell.get_height() * 1.7)
    axt.set_title("All retrieval metrics (%)", fontsize=10.5, loc="left")
    # evidence read by systems (27B)
    rd = [(s, ER.get(f"read:{s}_qwen3.5-27b-fp8")) for s in RAG]
    ax = fig.add_axes([0.06, 0.08, 0.42, 0.33])
    allread = [100 * float(r["OM_All@read"]) for _, r in rd]
    multi = [100 * sum(shown_all(s, i) for i in GIDS[1]) / len(GIDS[1]) for s in RAG]
    x = range(len(RAG))
    ax.bar([i - 0.2 for i in x], allread, 0.38, color=BLUE, label="all answerable")
    ax.bar([i + 0.2 for i in x], multi, 0.38, color=ORANGE, label="multi-document")
    for i in x:
        ax.text(i - 0.2, allread[i] + 1, f"{allread[i]:.0f}", ha="center", fontsize=6.5)
        ax.text(i + 0.2, multi[i] + 1, f"{multi[i]:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(list(x)); ax.set_xticklabels([NAME[s].replace(" (", "\n(") for s in RAG], fontsize=6.8)
    ax.set_ylim(0, 122); ax.set_ylabel("%"); clean(ax); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("27B: every gold OM shown to the reader", fontsize=10.5, loc="left")
    ax = fig.add_axes([0.56, 0.08, 0.40, 0.33])
    prec = [100 * float(r["cite_OM_precision"]) for _, r in rd]
    date = [100 * float(r["printed_date_correct"]) for _, r in rd]
    pages = [float(r["pages_read"]) for _, r in rd]
    ax.bar([i - 0.2 for i in x], prec, 0.38, color=AQUA, label="cited OMs that are gold")
    ax.bar([i + 0.2 for i in x], date, 0.38, color=YELLOW, label="printed issue date correct")
    for i in x:
        ax.text(i, 102, f"{pages[i]:.1f} pp.", ha="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(list(x)); ax.set_xticklabels([NAME[s].replace(" (", "\n(") for s in RAG], fontsize=6.8)
    ax.set_ylim(0, 125); ax.set_ylabel("%"); clean(ax); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("27B: citation quality (grey: average pages read)", fontsize=10.5, loc="left")
    pdf.savefig(fig); plt.close(fig)

    # 3. where systems falter
    fig = page("Where systems falter", "Accuracy (%) by evidence scope, reasoning type and answerability; counts in brackets.")
    ax = fig.add_axes([0.15, 0.05, 0.80, 0.72])
    rows = RAG + ["oracle_text", "oracle_vision", "closedbook_text"]
    heat(ax, [[acc(s, "27b-fp8", g) for g in GIDS] for s in rows], [NAME[s] for s in rows],
         [f"{n}\n({len(g)})" for (n, _), g in zip(GROUPS, GIDS)], "27B reader", split=[7.5])
    pdf.savefig(fig); plt.close(fig)

    fig = page("Where systems falter, by reader size",
               "Mean accuracy (%) of the six single-pass systems, and of the two agents, per group and reader.")
    for k, (sel, ttl) in enumerate([(SINGLE, "Six single-pass systems (mean)"), (["search_r1_text", "vrag_vision"], "Agents: Search-R1 and VRAG-RL (mean)")]):
        ax = fig.add_axes([0.13 + 0.45 * k, 0.08, 0.37, 0.70])
        M = [[sum(acc(s, m, g) for s in sel) / len(sel) for m, _ in READ] for g in GIDS]
        heat(ax, M, [f"{n} ({len(g)})" for (n, _), g in zip(GROUPS, GIDS)], [l for _, l in READ], ttl)
        if k: ax.set_yticklabels([])
    pdf.savefig(fig); plt.close(fig)

    # 4. answer outcomes (27B)
    fig = page("What the answers look like (27B)", "Judge verdict per answer. Answerable: fully / partly correct, wrong, or refused; unanswerable: refused (correct) or answered.")
    ax = fig.add_axes([0.20, 0.10, 0.55, 0.75])
    cats = [("full", "fully correct", BLUE), ("part", "partly correct", "#84b9f3"), ("wrong", "wrong", RED),
            ("ref", "refused (answerable)", YELLOW), ("uref", "refused (unanswerable, correct)", GREEN), ("uans", "answered an unanswerable", VIOLET)]
    rows = RAG + ["oracle_text", "oracle_vision", "closedbook_text"]
    for y, s in enumerate(rows):
        c = Counter()
        for i in qs:
            j = J[s, "27b-fp8"][i]
            if qs[i]["answerable"]:
                c["ref" if j["refused"] and j["correctness"] == 0 else {2: "full", 1: "part", 0: "wrong"}[j["correctness"]]] += 1
            else:
                c["uref" if j["correctness"] == 2 else "uans"] += 1
        left = 0
        for k, lab, col in cats:
            v = 100 * c[k] / len(qs)
            ax.barh(y, v, left=left, color=col, edgecolor="white", lw=1, label=lab if y == 0 else None)
            if v >= 4:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if col in (BLUE, RED, GREEN, VIOLET) else INK)
            left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([NAME[s] for s in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("% of all 552 answers")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    pdf.savefig(fig); plt.close(fig)

    # 5. toughness
    fig = page("How hard are the questions?",
               "Toughness = how many of the 32 RAG runs (8 systems × 4 readers) answer the question fully correctly.")
    ax = fig.add_axes([0.06, 0.45, 0.55, 0.38])
    h = Counter(KCOR.values())
    ax.bar(range(33), [h[n] for n in range(33)], color=[RED if n <= 8 else "#84b9f3" if n <= 24 else BLUE for n in range(33)])
    ax.set_xlabel("RAG runs (of 32) answering correctly"); ax.set_ylabel("questions"); clean(ax)
    ax.set_title("Distribution (red: very hard, at most 8 of 32)", fontsize=10.5, loc="left")
    tiers = [("Very hard (0-8)", 0, 8), ("Hard (9-16)", 9, 16), ("Medium (17-24)", 17, 24), ("Easy (25-32)", 25, 32)]
    TI = {t: [i for i in qs if lo <= KCOR[i] <= hi] for t, lo, hi in tiers}
    ax = fig.add_axes([0.68, 0.45, 0.28, 0.38])
    for y, (t, _, _) in enumerate(tiers):
        ids = TI[t]
        parts = [("single-doc.", sum(qs[i]["answerable"] and qs[i]["scope"] == "Single-document" for i in ids), "#84b9f3"),
                 ("multi-doc.", sum(qs[i]["answerable"] and qs[i]["scope"] == "Multi-document" for i in ids), BLUE),
                 ("unanswerable", sum(not qs[i]["answerable"] for i in ids), VIOLET)]
        left = 0
        for lab, v, col in parts:
            ax.barh(y, v, left=left, color=col, edgecolor="white", label=lab if y == 0 else None)
            if v >= 10: ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=7, color="white")
            left += v
    ax.set_yticks(range(4)); ax.set_yticklabels([t for t, _, _ in tiers]); ax.invert_yaxis()
    ax.set_xlabel("questions"); ax.set_xlim(0, 300); ax.legend(frameon=False, fontsize=7, loc="lower right")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Evidence scope by tier", fontsize=10.5, loc="left")
    ax = fig.add_axes([0.06, 0.07, 0.90, 0.28])
    rs = ["Direct Lookup", "Temporal", "Enumerative", "Cross-reference", "Comparative", "Conditional selection", "Inferential"]
    x = range(len(rs)); wd = 0.2
    for k, (t, _, _) in enumerate(tiers):
        tot = [sum(qs[i]["reasoning"] == r for i in qs if qs[i]["answerable"]) for r in rs]
        v = [100 * sum(qs[i]["reasoning"] == r for i in TI[t]) / n for r, n in zip(rs, tot)]
        ax.bar([i + (k - 1.5) * wd for i in x], v, wd * 0.92, color=[RED, ORANGE, "#84b9f3", BLUE][k], label=t)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{r} ({sum(qs[i]['reasoning'] == r for i in ANS)})" for r in rs], fontsize=8)
    ax.set_ylabel("% of that type"); clean(ax); ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper right")
    ax.set_title("Each reasoning type split across tiers (answerable)", fontsize=10.5, loc="left")
    pdf.savefig(fig); plt.close(fig)

    # 6. why the very hard questions fail
    hard = sorted([i for i in qs if KCOR[i] <= 8], key=lambda i: (KCOR[i], i))
    RS = {i: reason(i) for i in hard}
    fig = page(f"Why the {len(hard)} very hard questions fail",
               "Very hard = at most 8 of 32 RAG runs fully correct. Reason from the 27B single-pass answers and the 27B gold-document run (rules on the last page).")
    ax = fig.add_axes([0.27, 0.50, 0.30, 0.33])
    rc = Counter(RS.values())
    order = ["reading", "retrieval-miss", "gold-docs-fail", "refused", "wrong-answer"]
    ax.barh(range(len(order)), [rc[o] for o in order], color=[RCOL[o] for o in order])
    for y, o in enumerate(order):
        ax.text(rc[o] + 0.5, y, str(rc[o]), va="center", fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([wrap(RLAB[o], 34) for o in order], fontsize=8); ax.invert_yaxis()
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Failure reason", fontsize=10.5, loc="left")
    ax = fig.add_axes([0.66, 0.50, 0.30, 0.33])
    tc = Counter(qs[i]["reasoning"] if qs[i]["answerable"] else "Unanswerable" for i in hard)
    ks = [k for k, _ in tc.most_common()]
    ax.barh(range(len(ks)), [tc[k] for k in ks], color=BLUE)
    for y, k in enumerate(ks):
        ax.text(tc[k] + 0.3, y, str(tc[k]), va="center", fontsize=8)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=8); ax.invert_yaxis()
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Reasoning type", fontsize=10.5, loc="left")
    ax = fig.add_axes([0.14, 0.08, 0.82, 0.32])
    cross = Counter((qs[i]["scope"] if qs[i]["answerable"] else "n/a", RS[i]) for i in hard)
    scopes = ["Single-document", "Multi-document", ""]
    left = [0] * 3
    for o in order:
        v = [cross[(s or "n/a", o)] for s in scopes]
        ax.barh(range(3), v, left=left, color=RCOL[o], edgecolor="white", label=RLAB[o])
        for y in range(3):
            if v[y] >= 3: ax.text(left[y] + v[y] / 2, y, str(v[y]), ha="center", va="center", fontsize=7.5, color="white")
        left = [a + b for a, b in zip(left, v)]
    ax.set_yticks(range(3)); ax.set_yticklabels(["Single-document", "Multi-document", "Unanswerable"]); ax.invert_yaxis()
    ax.set_xlabel("questions"); ax.set_xlim(0, max(left) * 1.75); ax.legend(frameon=False, fontsize=7, loc="center right")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Failure reason by evidence scope", fontsize=10.5, loc="left")
    pdf.savefig(fig); plt.close(fig)

    # 7+. the list
    per = 13
    for p0 in range(0, len(hard), per):
        chunk = hard[p0:p0 + per]
        fig = page(f"Very hard questions ({p0 + 1}-{p0 + len(chunk)} of {len(hard)})",
                   "Correct = RAG runs fully correct of 32 · Gold = 27B with gold docs, text/image (2 full, 1 partial, 0 wrong) · "
                   "Judge = Gemma's reason for the 27B naive (text) answer")
        ax = fig.add_axes([0.02, 0.04, 0.96, 0.86]); ax.axis("off")
        cells, colors = [], []
        for i in chunk:
            q = qs[i]
            typ = f"{q['scope'] if q['answerable'] else 'Unanswerable'}\n{(q['reasoning'] + ' · ') if q['answerable'] else ''}{q['answer_type'] or '-'}"
            gold = f"{J['oracle_text', '27b-fp8'][i]['correctness']}/{J['oracle_vision', '27b-fp8'][i]['correctness']}"
            cells.append([i, wrap(q["question"], 68, 4), typ, f"{KCOR[i]}", gold, wrap(RLAB[RS[i]], 30),
                          wrap(J["naive_text", "27b-fp8"][i]["reason"], 50, 4)])
            colors.append(["white", "white", "white", "white", "white", RCOL[RS[i]] + "33", "white"])
        tb = ax.table(cellText=cells, cellColours=colors, loc="upper center", cellLoc="left",
                      colLabels=["ID", "Question", "Scope / reasoning · info need", "Correct", "Gold", "Reason", "Judge (27B naive, text)"],
                      colWidths=[0.07, 0.33, 0.13, 0.05, 0.04, 0.15, 0.23])
        tb.auto_set_font_size(False); tb.set_fontsize(6.3)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("#D0D4D9")
            cell.set_height(0.072 if r else 0.03)
            if r == 0:
                cell.set_facecolor("#F3F5F7"); cell.set_text_props(weight="bold")
            cell.get_text().set_va("center")
        pdf.savefig(fig); plt.close(fig)

    # easy: every system answers (27B)
    easy = [i for i in qs if all(J[s, "27b-fp8"][i]["correctness"] == 2 for s in RAG)]
    e3 = {i for i in easy if all(J[s, m][i]["correctness"] == 2 for s in RAG for m in ("4b", "9b"))}
    e32 = {i for i in easy if KCOR[i] == 32}
    easy.sort(key=lambda i: (-KCOR[i], i))
    fig = page(f"The {len(easy)} easy questions: every system answers them (27B)",
               f"All 8 RAG systems fully correct with the 27B reader. {len(e3)} of them also with the 4B and 9B readers; "
               f"{len(e32)} in all 32 runs (the 2B agents rarely answer anything).")
    ax = fig.add_axes([0.20, 0.10, 0.34, 0.72])
    ks = ["Direct Lookup", "Temporal", "Enumerative", "Cross-reference", "Comparative", "Conditional selection",
          "Inferential", "Unanswerable"]
    typ = lambda i: qs[i]["reasoning"] if qs[i]["answerable"] else "Unanswerable"
    tot, ec = Counter(typ(i) for i in qs), Counter(typ(i) for i in easy)
    ax.barh(range(len(ks)), [tot[k] for k in ks], color="#E3E7EC", label="all questions of the type")
    ax.barh(range(len(ks)), [ec[k] for k in ks], color=GREEN, label="answered by every system (27B)")
    for y, k in enumerate(ks):
        ax.text(tot[k] + 3, y, f"{ec[k]} of {tot[k]} ({100 * ec[k] / tot[k]:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks); ax.invert_yaxis(); ax.set_xlim(0, max(tot.values()) * 1.45)
    ax.set_xlabel("questions"); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Easy questions by reasoning type", fontsize=10.5, loc="left")
    ax = fig.add_axes([0.66, 0.10, 0.30, 0.72])
    sc = [("Single-document", lambda i: qs[i]["answerable"] and qs[i]["scope"] == "Single-document"),
          ("Multi-document", lambda i: qs[i]["answerable"] and qs[i]["scope"] == "Multi-document"),
          (">4 evidence pp.", lambda i: qs[i]["answerable"] and qs[i]["batch"] == "batch0long"),
          ("Unanswerable", lambda i: not qs[i]["answerable"])]
    for y, (lab, f) in enumerate(sc):
        n, e = sum(map(f, qs)), sum(map(f, easy))
        ax.barh(y, n, color="#E3E7EC"); ax.barh(y, e, color=GREEN)
        ax.text(n + 3, y, f"{e} of {n} ({100 * e / n:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(range(len(sc))); ax.set_yticklabels([l for l, _ in sc]); ax.invert_yaxis(); ax.set_xlim(0, 450)
    ax.set_xlabel("questions")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Easy questions by evidence scope", fontsize=10.5, loc="left")
    pdf.savefig(fig); plt.close(fig)

    per = 26
    for p0 in range(0, len(easy), per):
        chunk = easy[p0:p0 + per]
        fig = page(f"Easy questions ({p0 + 1}-{p0 + len(chunk)} of {len(easy)})",
                   "All 8 systems fully correct with the 27B reader · Correct = RAG runs fully correct of 32 · "
                   "Level: dark green = all 32 runs, green = all 4B/9B/27B runs, light = 27B only")
        ax = fig.add_axes([0.02, 0.04, 0.96, 0.86]); ax.axis("off")
        cells, colors = [], []
        for i in chunk:
            q = qs[i]
            lvl, col = (("all 32 runs", GREEN + "99") if i in e32 else ("4B, 9B, 27B", GREEN + "55") if i in e3
                        else ("27B only", GREEN + "1f"))
            cells.append([i, wrap(q["question"], 112, 2),
                          f"{q['scope'] if q['answerable'] else 'Unanswerable'} · "
                          f"{(q['reasoning'] + ' · ') if q['answerable'] else ''}{q['answer_type'] or '-'}",
                          f"{KCOR[i]}", lvl])
            colors.append(["white", "white", "white", "white", col])
        tb = ax.table(cellText=cells, cellColours=colors, loc="upper center", cellLoc="left",
                      colLabels=["ID", "Question", "Scope · reasoning · info need", "Correct", "Level"],
                      colWidths=[0.07, 0.54, 0.25, 0.05, 0.09])
        tb.auto_set_font_size(False); tb.set_fontsize(6.3)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("#D0D4D9"); cell.set_height(0.0325 if r else 0.025)
            if r == 0:
                cell.set_facecolor("#F3F5F7"); cell.set_text_props(weight="bold")
        pdf.savefig(fig); plt.close(fig)

    # last: method notes
    fig = page("Notes")
    notes = [
        "Accuracy: share of answers that Gemma-4-31B-it judges fully correct against the gold answer. For unanswerable questions only a refusal is fully correct.",
        "Readers: Qwen3.5 2B, 4B, 9B (A100) and 27B-FP8 (L40S); greedy decoding, thinking off, at most 2,048 output tokens. 27B and 2B ran on the L40S, 9B and 4B on the A100.",
        "Gold documents: the gold pages with the same notice expansion, page budget and prompt as the systems; for unanswerable items, the related notices. Closed-book: no documents.",
        "Retrieval metrics: from s08_eval_retrieval.py (work/eval_retrieval.csv), answerable items. HippoRAG 2 rankings use the 27B graph and filter.",
        "Toughness: number of the 32 RAG runs (8 systems x 4 readers) answering fully correctly. Defined from these same runs, so it describes current systems, not an independent difficulty label.",
        "Failure reason (27B, six single-pass systems, majority = at least 4 of 6), in this order: unanswerable -> 'answered an unanswerable'; gold-document runs (text and image) both not fully "
        "correct -> 'wrong even with gold documents'; at least 4 refusals -> 'refused'; fewer than 4 runs shown every gold OM -> 'retrieval miss'; otherwise -> 'reading / combining'.",
        "Easy: all 8 RAG systems fully correct with the 27B reader. Level marks whether the 4B and 9B readers (all 8 systems) and all 32 runs also get it right.",
        "'Wrong even with gold documents' questions are the first place to check the gold answer and evidence.",
        "Reasoning labels of the 21 added items (H-01..H-11, U-01..U-10) come from www_submission/www_paper/stats/labels_added_items.csv.",
    ]
    y = 0.86
    for n in notes:
        fig.text(0.05, y, "• " + "\n   ".join(textwrap.wrap(n, 150)), fontsize=9, color=INK, va="top")
        y -= 0.022 * (1.6 + len(textwrap.wrap(n, 150)))
    pdf.savefig(fig); plt.close(fig)

print("wrote", OUT)
