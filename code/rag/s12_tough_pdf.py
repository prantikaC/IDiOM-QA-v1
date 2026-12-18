"""Visual overview (PDF) of the interim tough-question results, from s11_tough_interim.py's per_answer.csv.
No LLM judge: "right" = every date and number of the gold appears in the answer (dates normalised across formats).
usage: python s11_tough_interim.py && python s12_tough_pdf.py
"""
import csv
import json
import re
import textwrap
import time
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import config as C

D = C.ROOT / "work/reports/qwen3.5-27b-fp8/tough_interim"
OLD, NEW, LIGHT, INK, MUTED, GRID = "#A7ADB4", "#2F6FDE", "#A9C4F5", "#1F2328", "#5F6670", "#EEF0F2"
NAMES = {"naive_text": "Naive · text", "naive_vision": "Naive · vision", "hybrid_text": "Hybrid · text",
         "hybrid_vision": "Hybrid · vision", "graph_text": "Graph · text", "graph_vision": "Graph · vision",
         "search_r1_text": "Search-R1 · text", "vrag_vision": "VRAG · vision"}
SINGLE = ("naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#D0D4D9",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

R = list(csv.DictReader(open(D / "per_answer.csv", encoding="utf-8")))
T = lambda x: x == "True"
has_kf = lambda r, p: r.get(f"{p}_kf") not in ("", None)
right = lambda r, p: has_kf(r, p) and float(r[f"{p}_kf"]) == 1.0
both = lambda r: T(r.get("new_have", "")) and T(r.get("v7_have", ""))
STAMP = time.strftime("%d %b %Y, %H:%M")
SHOWN = {s for s in NAMES if any(r["system"] == s and T(r.get("new_have", "")) for r in R)}


# ---------------------------------------------------------------- error categories (new answers)
def ref_only(gold, missing):
    """True if every missing number occurs in the gold only inside a reference / file number (e.g. AD/TRC/008)."""
    toks = re.findall(r"\S+", gold)
    for m in missing.split():
        occ = [t for t in toks if m in re.sub(r"(?<=\d),(?=\d)", "", t)]
        if not occ or not all("/" in t or "(" in t or re.search(r"[A-Za-z]-?\d|\d-?[A-Za-z]{2}", t) for t in occ):
            return False
    return True


CATS = [  # key, label, colour
    ("ok", "Right: all gold dates and numbers given", NEW),
    ("detail", "Right in substance: only notice dates / file numbers left out", LIGHT),
    ("wrongval", "Had all gold pages: wrong or missing values", "#E8833A"),
    ("hadref", "Had all gold pages: refused", "#F5C79E"),
    ("missans", "Missed some gold pages: incomplete or wrong answer", "#6B7280"),
    ("missref", "Missed some gold pages: refused", "#C4C9CF"),
]
CLAB = {k: l for k, l, _ in CATS}
CCOL = {k: c for k, _, c in CATS}


def cat(r, p="new"):
    if right(r, p):
        return "ok"
    if not T(r[f"{p}_all_gold_pages"]):
        return "missref" if T(r[f"{p}_refused"]) else "missans"
    if T(r[f"{p}_refused"]):
        return "hadref"
    if not r[f"{p}_missing_numbers"] or ref_only(r["gold"], r[f"{p}_missing_numbers"]):
        return "detail"
    return "wrongval"


# ---------------------------------------------------------------- helpers
def style(ax, title, note=""):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=16 if note else 8)
    if note:
        ax.text(0, 1.012, note, transform=ax.transAxes, fontsize=8, color=MUTED)


def rates(group, metric, systems=NAMES):
    out = []
    for s in systems:
        rs = [r for r in R if r["system"] == s and group in r["group"] and T(r["answerable"]) and both(r)]
        if metric == "right":
            rs = [r for r in rs if has_kf(r, "new") and has_kf(r, "v7")]
            f = right
        elif metric == "pages":
            f = lambda r, p: T(r[f"{p}_all_gold_pages"])
        else:
            f = lambda r, p: T(r[f"{p}_refused"])
        if rs:
            out.append((NAMES[s], 100 * sum(f(r, "v7") for r in rs) / len(rs), 100 * sum(f(r, "new") for r in rs) / len(rs), len(rs)))
    return out


def paired(ax, rows, title, note, lower_better=False):
    rows = rows[::-1]
    h = 0.36
    for i, r in enumerate(rows):
        ax.barh(i + h / 2, r[1], h - 0.05, color=OLD, label="v7 (before)" if i == 0 else None)
        ax.barh(i - h / 2, r[2], h - 0.05, color=NEW, label="now (whole documents)" if i == 0 else None)
        ax.text(r[2] + 1, i - h / 2, f"{r[2]:.0f}%", va="center", fontsize=8, color=INK, fontweight="bold")
        ax.text(r[1] + 1, i + h / 2, f"{r[1]:.0f}%", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r[0]}  (n={r[3]})" for r in rows], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    style(ax, title, note)
    ax.legend(loc="lower right", frameon=False, fontsize=8)


def question_outcomes(group):
    by = defaultdict(list)
    for r in R:
        if group in r["group"] and T(r["answerable"]) and both(r):
            by[r["qid"]].append(r)
    res = {"v7": [0, 0, 0], "new": [0, 0, 0]}
    for rs in by.values():
        if not any(has_kf(r, "new") for r in rs):
            continue
        for p in ("v7", "new"):
            if any(right(r, p) for r in rs):
                res[p][0] += 1
            elif any(T(r[f"{p}_all_gold_pages"]) for r in rs):
                res[p][1] += 1
            else:
                res[p][2] += 1
    return res


def outcomes(ax, res, title, note=""):
    names = ["right by ≥1 system", "no system right, but ≥1 system saw all gold pages",
             "no system right, and no system saw all gold pages"]
    cols = [NEW, LIGHT, OLD]
    rows = [("now", res["new"]), ("v7 (before)", res["v7"])]
    for i, (lab, d) in enumerate(rows):
        left = 0
        for k in range(3):
            ax.barh(i, d[k], left=left, color=cols[k], height=0.55, edgecolor="white", linewidth=2,
                    label=names[k] if i == 0 else None)
            if d[k]:
                ax.text(left + d[k] / 2, i, str(d[k]), ha="center", va="center", fontsize=9.5,
                        color=INK if k == 1 else "white", fontweight="bold")
            left += d[k]
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, sum(res["new"])); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    style(ax, title, note)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.06), ncol=1, frameon=False, fontsize=8)


def tile(fig, x, y, big, small):
    fig.text(x, y, big, fontsize=21, fontweight="bold", color=NEW)
    fig.text(x, y - 0.024, small, fontsize=8, color=MUTED, va="top", linespacing=1.35)


def header(fig, title, sub):
    fig.text(0.06, 0.958, title, fontsize=15, fontweight="bold", color=INK)
    fig.text(0.06, 0.94, sub, fontsize=8.5, color=MUTED)
    fig.text(0.94, 0.02, f"IDiOM-QA · 27B interim · {STAMP} IST · no LLM judge", fontsize=7, color=MUTED, ha="right")


def table(fig, rect, cols, rows, widths, fs=7.6, header_bg="#F3F5F7"):
    ax = fig.add_axes(rect); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=cols, colWidths=widths, loc="upper left", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(fs)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("#E3E6EA"); c.set_linewidth(0.6)
        if i == 0:
            c.set_facecolor(header_bg); c.set_text_props(fontweight="bold", color=INK)
    tb.scale(1, 1.32)
    return tb


def para(fig, x, y, text, width=118, fs=8.6, color=INK):
    fig.text(x, y, "\n".join(textwrap.fill(t, width) if t else "" for t in text.split("\n")), fontsize=fs, color=color,
             va="top", linespacing=1.45)


# ---------------------------------------------------------------- numbers used on several pages
res1a, reslong = question_outcomes("1a"), question_outcomes("long")
right1a, pages1a, ref1a = rates("1a", "right"), rates("1a", "pages"), rates("1a", "refused")
rightL, pagesL, refL = rates("long", "right"), rates("long", "pages"), rates("long", "refused")
NEWA = [r for r in R if T(r.get("new_have", "")) and T(r["answerable"]) and has_kf(r, "new")]
for r in NEWA:
    r["cat"] = cat(r)
def avg(rows, single=True):
    sel = [x for x in rows if (x[0] in [NAMES[s] for s in SINGLE]) == single and x[3] >= 20]  # skip systems with < 20 answers
    return (sum(x[1] for x in sel) / max(1, len(sel)), sum(x[2] for x in sel) / max(1, len(sel)))

with PdfPages(D / "tough_overview.pdf") as pdf:
    # ================================================================ page 1: overview
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Tough questions: v7 vs. whole-document reading",
           "Qwen3.5-27B · 73 hardest questions (v7: 0–4 of 32 runs correct) + 34 long-evidence questions (gold > 4 pages); 19 overlap")
    n1a = sum(res1a["new"])
    fig.text(0.06, 0.905, f"Hardest questions answered right by at least one system: {res1a['v7'][0]} in v7 → {res1a['new'][0]} now (of {n1a})",
             fontsize=10.5, fontweight="bold", color=INK)
    # tiles: one row per system family (average of the per-system % in that family)
    fams = [("Single-pass: naive + graph (+ hybrid once it has ≥ 20 answers)", True), ("Agents: Search-R1 + VRAG (choose their own searches)", False)]
    for k, (lab, single) in enumerate(fams):
        y = 0.865 - k * 0.085
        fig.text(0.06, y + 0.008, lab, fontsize=8.8, fontweight="bold", color=MUTED)
        a, b, c = avg(right1a, single), avg(pages1a, single), avg(ref1a, single)
        for x, (v, txt) in zip((0.06, 0.37, 0.68), ((a, "answers right"), (b, "reader saw all gold pages"),
                                                    (c, "answerable questions refused"))):
            fig.text(x, y - 0.03, f"{v[0]:.0f}% → {v[1]:.0f}%", fontsize=19, fontweight="bold", color=NEW)
            fig.text(x, y - 0.045, f"{txt} (v7 → now)", fontsize=8, color=MUTED)
    ax = fig.add_axes([0.25, 0.43, 0.67, 0.24])
    paired(ax, right1a, "Answers right, per system (73 hardest questions)",
           "“Right” = every gold date and number is in the answer (any date format). n = questions with both answers.")
    para(fig, 0.06, 0.37,
         "How to read this report\n"
         "• v7 (grey) = the 27B's answers from the earlier v7 runs: the reader got single pages (10 per question).\n"
         "• now (blue) = this rerun: every retrieved page brings the rest of its notice (the whole notice if it has ≤ 3 pages, "
         "otherwise the page before and after), so annexure pages with the figures are no longer lost.\n"
         "• Both are scored the same way against the current gold answers. This is a quick automatic check, not the LLM "
         "judge; the Gemma judge will give the final verdict.\n"
         "• Percentages in the tiles are the plain average of the systems in that row. Hybrid has only just started.", width=118)
    fig.text(0.06, 0.245, "Answers so far per system, how many are right, and how many pages the reader was shown",
             fontsize=10, fontweight="bold", color=INK)
    cov = []
    for s in NAMES:
        rs = [r for r in R if r["system"] == s and T(r.get("new_have", ""))]
        bud = Counter(str(r.get("new_budget", "")) for r in rs)
        if s == "search_r1_text":
            pages = "up to 6 pages per search (unchanged)"
        elif s == "vrag_vision":
            pages = f"≤ 20 images: {bud.get('20img', 0)}; ≤ 10 images: {bud.get('10img', 0)}"
        elif not rs:
            pages = "not started yet"
        else:
            pages = "; ".join(f"{k} pages: {v} answers" for k, v in sorted(bud.items(), key=lambda t: -int(t[0])))
        def acc(g):
            a = [r for r in rs if g in r['group']]
            chk = [r for r in a if T(r["answerable"]) and has_kf(r, "new")]
            k = sum(right(r, "new") for r in chk)
            return len(a), (f"{k} of {len(chk)} ({100 * k / len(chk):.0f}%)" if chk else "–")
        n1, c1 = acc("1a"); nl, cl = acc("long"); _, ct = acc("")   # "" matches every tough question (88 unique)
        cov.append([NAMES[s], f"{n1} / 73", c1, f"{nl} / 34", cl, ct, pages])
    allr = [r for r in R if T(r.get("new_have", "")) and T(r["answerable"]) and has_kf(r, "new")]

    def tot(g):
        a = [r for r in allr if g in r["group"]]
        k = sum(right(r, "new") for r in a)
        return f"{k} of {len(a)} ({100 * k / len(a):.0f}%)" if a else "–"
    cov.append(["All systems", "", tot("1a"), "", tot("long"), tot(""), "answers pooled over systems"])
    tb = table(fig, [0.02, 0.055, 0.96, 0.19], ["System", "Hardest:\nanswered", "Hardest:\nright", "Long-evid.:\nanswered",
                                               "Long-evid.:\nright", "All tough (88):\nright", "Pages shown to the reader"], cov,
               [0.12, 0.08, 0.13, 0.08, 0.13, 0.13, 0.33], fs=6.9)
    for j in range(7):
        tb[len(cov), j].set_text_props(fontweight="bold"); tb[len(cov), j].set_facecolor("#F3F5F7")
    fig.text(0.06, 0.04, "Right = all gold dates and numbers in the answer, out of the answered questions whose gold has dates/numbers "
             "(2 hardest and 1 long question have none).\n20 pages = made before tonight's switch (still valid for long-evidence "
             "questions); the hardest questions are being rerun with 10 pages.", fontsize=7, color=MUTED, va="center")
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 2: retrieval and refusals
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Did the reader get the evidence, and did it answer?", "73 hardest questions · per system, v7 vs. now")
    ax = fig.add_axes([0.25, 0.60, 0.67, 0.29])
    paired(ax, pages1a, "Reader saw all gold pages",
           "Single-pass systems: pages after whole-notice expansion. Agents: all pages their searches returned.")
    ax = fig.add_axes([0.25, 0.22, 0.67, 0.29])
    paired(ax, ref1a, "Refused although the answer is in the corpus (lower is better)", "Refusal = phrase match in the answer.")
    a, b = avg(pages1a, False), avg(ref1a, False)
    para(fig, 0.06, 0.15,
         f"• Whole-notice reading lifts gold coverage for naive and graph from about {avg(pages1a)[0]:.0f}% to "
         f"{avg(pages1a)[1]:.0f}%, and halves their false refusals: in v7 the reader often had page 1 of a notice but not "
         "the annexure page that holds the figures.\n"
         f"• The agents gain less (gold coverage {a[0]:.0f}% → {a[1]:.0f}%, refusals {b[0]:.0f}% → {b[1]:.0f}%): they "
         "issue few searches and stop early, so missing notices are never fetched.", width=120)
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 3: question-level and long evidence
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Question by question, and the long-evidence questions",
           "Each question counted once across the systems that have both a v7 and a new answer")
    ax = fig.add_axes([0.16, 0.80, 0.76, 0.09])
    outcomes(ax, res1a, f"73 hardest questions ({n1a} with dates/numbers in the gold)")
    ax = fig.add_axes([0.16, 0.585, 0.76, 0.09])
    outcomes(ax, reslong, f"34 long-evidence questions ({sum(reslong['new'])} with dates/numbers in the gold)")
    ax = fig.add_axes([0.25, 0.08, 0.30, 0.37])
    paired(ax, [(n, v, w, k) for n, v, w, k in rightL], "Long evidence: answers right", "")
    ax.legend().remove(); ax.set_xlim(0, 100)
    ax = fig.add_axes([0.66, 0.08, 0.27, 0.37])
    rowsP = pagesL[::-1]
    for i, r in enumerate(rowsP):
        ax.barh(i + 0.18, r[1], 0.31, color=OLD); ax.barh(i - 0.18, r[2], 0.31, color=NEW)
        ax.text(r[2] + 1, i - 0.18, f"{r[2]:.0f}%", va="center", fontsize=7.5, fontweight="bold")
        ax.text(r[1] + 1, i + 0.18, f"{r[1]:.0f}%", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(rowsP))); ax.set_yticklabels([]); ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    style(ax, "… saw all gold pages")
    para(fig, 0.06, 0.505, "Grey = v7, blue = now. Long-evidence questions gain little: they need 5–18 notices, more than "
         "the agents ever fetch, and the 20-page budget fills with the top notices' other pages before the lower-ranked gold "
         "notices get in.", width=120, fs=8.3)
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 4: error analysis
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Why answers fail: error analysis of the new answers",
           "All new answers on the tough questions (hardest + long), answerable, gold with dates/numbers")
    ax = fig.add_axes([0.20, 0.60, 0.74, 0.30])
    order = [s for s in NAMES if s in SHOWN]
    labels = ["All systems"] + [NAMES[s] for s in order]
    groups = [NEWA] + [[r for r in NEWA if r["system"] == s] for s in order]
    for i, rs in enumerate(groups[::-1]):
        cnt = Counter(r["cat"] for r in rs)
        left = 0
        for k, _, col in CATS:
            v = 100 * cnt[k] / len(rs)
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.5)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if col in (NEW, "#E8833A", "#6B7280") else INK)
            left += v
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([f"{l}  (n={len(g)})" for l, g in zip(labels[::-1], groups[::-1])], fontsize=8.5)
    ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    style(ax, "Outcome of each answer (% of the system's answers)")
    for k, lab, col in CATS:
        ax.barh(0, 0, color=col, label=lab)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, -0.06), ncol=2, frameon=False, fontsize=7.8)
    tot = Counter(r["cat"] for r in NEWA); N = len(NEWA)
    P = lambda k: f"{100 * tot[k] / N:.0f}%"
    ex = {}
    for r in NEWA:
        ex.setdefault(r["cat"], []).append(r)
    para(fig, 0.06, 0.445,
         f"1. Retrieval: some gold pages never reached the reader ({P('missans')} answered anyway, {P('missref')} refused). "
         "Nearly all are multi-document questions; the last gold notices rank 20th to beyond 50th (page 6). Agents "
         "dominate this group because they stop after one or two searches.\n"
         f"2. Reading / reasoning with all gold pages present ({P('wrongval')} wrong or missing values, {P('hadref')} refused). "
         "Typical causes, seen in the answers:\n"
         "   – incomplete lists: W-f6416d66 asks for five TRC advertisements; the answer names four and adds a 2024 one.\n"
         "   – picked the wrong or older notice: N-008 gives DA 55% for August 2025, the rate before the 27 Nov 2025 revision "
         "to 58%; W-cb67205d cites a leave OM instead of the income-tax notice.\n"
         "   – one leg of a comparison missing: the answer covers one notice in detail and the other only in passing.\n"
         f"3. Right in substance ({P('detail')}): the answer has the facts asked for but leaves out the notice dates or file "
         "numbers that the gold cites (e.g. W-6c4de9b5, W-72ae1c5e). A judge would likely accept most of these.\n"
         f"4. Cut-off answers are rare ({sum(T(r.get('new_cut_off', '')) for r in NEWA)} of {N}): the 2,048-token limit is no "
         "longer a factor.", width=118, fs=8.4)
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 5: by question kind
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Which kinds of question stay hard", "Answers right (% of answers, all systems pooled), v7 vs. now; tough questions only")

    def by(ax, key, title, minn=8):
        g = defaultdict(lambda: [0, 0, 0, 0])
        for r in R:
            if T(r["answerable"]) and both(r) and has_kf(r, "new") and has_kf(r, "v7"):
                x = g[r[key] or "–"]
                x[0] += right(r, "v7"); x[1] += right(r, "new"); x[2] += 1
        rows = sorted(((k, 100 * v[0] / v[2], 100 * v[1] / v[2], v[2]) for k, v in g.items() if v[2] >= minn),
                      key=(lambda t: t[0]) if key == "oms_bin" else (lambda t: -t[2]))
        paired(ax, rows, title, "n = answers")
        ax.set_xlim(0, 100)

    by(fig.add_axes([0.27, 0.66, 0.65, 0.24]), "reasoning", "By reasoning type")
    by(fig.add_axes([0.27, 0.42, 0.65, 0.14]), "scope", "By scope")
    for r in R:
        n = int(r["n_gold_oms"] or 0)
        r["oms_bin"] = "1 notice" if n == 1 else "2 notices" if n == 2 else "3–4 notices" if n <= 4 else "5+ notices"
    by(fig.add_axes([0.27, 0.15, 0.65, 0.18]), "oms_bin", "By number of gold notices")
    para(fig, 0.06, 0.09, "Multi-document, enumerative and temporal questions stay hard: they need every gold notice in the "
         "context and the reader must list or order them all. Single-document lookups gain most from whole-notice reading.",
         width=120)
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 6: questions no system gets right
    fig = plt.figure(figsize=(8.27, 11.69))
    header(fig, "Questions no system answers right yet", "Hardest + long-evidence; sorted by how far down the ranking the last gold page is")
    rank = {}
    for l in open(C.WORK / "retrieval/colqwen.jsonl"):
        x = json.loads(l); rank[x["qid"]] = x["pids"]
    qrows = defaultdict(list)
    for r in NEWA:
        qrows[r["qid"]].append(r)
    gold_pages = {}
    for f in C.BATCH_DIR.glob("batch*.jsonl"):
        for l in open(f):
            q = json.loads(l)
            gold_pages[q["qid"]] = [f"{e['om']}#p{p}" for e in q.get("evidence") or [] for p in e.get("pages") or []]
    rows = []
    for qid, rs in qrows.items():
        if any(c["cat"] in ("ok",) for c in rs):
            continue
        rk = [rank[qid].index(g) + 1 if g in rank.get(qid, []) else 99 for g in gold_pages[qid]]
        cc = Counter(c["cat"] for c in rs).most_common(1)[0][0]
        q0 = rs[0]
        rows.append((max(rk) if rk else 0, [qid, textwrap.shorten(q0["question"], 72, placeholder="…"), q0["reasoning"][:12],
                                            q0["n_gold_oms"], ">50" if max(rk or [0]) == 99 else str(max(rk or [0])),
                                            f"{sum(c['cat'] == 'detail' for c in rs)}/{len(rs)}",
                                            {"missans": "missed pages", "missref": "missed → refused", "wrongval": "wrong values",
                                             "hadref": "refused", "detail": "dates/file nos only"}[cc]]))
    rows = [x[1] for x in sorted(rows, key=lambda t: -t[0])][:46]
    table(fig, [0.04, 0.05, 0.92, 0.87], ["qid", "question", "reasoning", "gold\nnotices", "last gold\nrank", "subst.\nright", "most common outcome"],
          rows, [0.09, 0.47, 0.1, 0.06, 0.07, 0.06, 0.15], fs=6.6)
    pdf.savefig(fig); plt.close(fig)
print(D / "tough_overview.pdf")
