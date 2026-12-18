"""Automatic evidence spans for the answerable release items that have none in evidence_spans_V42.json
(the later-added hard questions and the H items; translations inherit spans from their English source).

For each (question, gold notice) pair: split the notice's gold pages into sentences, score each sentence by the
gold answer's key facts it contains (numbers and dates, reference numbers, capitalised names, rare words), and pick
greedily up to 3 sentences that add new facts. Every span is an exact substring of the transcription
(offsets into the transcript file, as in V42). The one notice without a transcription (NQ-16's
CSIR-HRDG_Fellowship_09_12_2021) is aligned against its Tesseract OCR text ("source": "ocr").
Writes data/eval/v5_www/evidence_spans/evidence_spans_auto_hard_2026-12-18.json; reads only.
usage: python scripts/align_spans_hard.py
"""
import json, re, glob, math, collections
from pathlib import Path

ROOT = Path("/home/debarshi/Prantika/IDiOM_RAG")
QA = ROOT / "IDiOM-QA_release_1.0/data/qa/idiom_qa_1.0.json"
TR = ROOT / "data/eval/v5_www/IDiOM-QA_validation_v5/corpus"
OCR = ROOT / "rag_www_docaware/work_proposed_nq16/ocr.jsonl"
OUT = ROOT / "data/eval/v5_www/evidence_spans/evidence_spans_auto_hard_2026-12-18.json"
STOP = set("""a an the of in on at to for and or by with from is are was were be been this that these those it its as
which who whom what when where how not no yes per each any all only also than then there their his her he she they
will would shall may can could should must has have had do does did under over into after before about such other""".split())
MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october november december".split(), 1)}


def norm_num(s):
    return s.replace(",", "").lstrip("0") or "0"


def keys(text):
    """Key facts of a gold answer: numbers (commas removed), date parts, reference-like tokens, content words."""
    t = text.lower()
    k = set()
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", t):
        k.add("#" + norm_num(m.group(0)))
    for m in re.finditer(r"\b(" + "|".join(MONTHS) + r")\b", t):
        k.add("#m" + str(MONTHS[m.group(1)]))
    for w in re.findall(r"[a-z][a-z\-]{2,}", t):
        if w not in STOP:
            k.add(w)
    return k


def sent_keys(s):
    k = keys(s)
    for m in re.finditer(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b", s):      # 05.02.2025 -> day/month/year parts
        d, mo, y = m.groups()
        k |= {"#" + norm_num(d), "#m" + str(int(mo)), "#" + (y if len(y) == 4 else "20" + y)}
    return k


def transcript(om):
    f = glob.glob(str(TR / "*" / "*_om_text_files" / f"{om}.txt"))
    if f:
        return open(f[0], encoding="utf-8").read(), "transcript"
    for l in open(OCR, encoding="utf-8"):
        r = json.loads(l)
        if r["pid"] == f"{om}#p1":
            return "--- PAGE 1 ---\n" + r["text"], "ocr"
    return None, None


ABBR = re.compile(r"(?:\b(?:Rs|No|Nos|Dr|Prof|Mr|Mrs|Ms|Sl|viz|e\.g|i\.e|vs|etc|Govt|Dept|approx|p\.m|a\.m|Ph|M|B|Sc|Tech|Engg)|\b[A-Z])\.$")


def sentences(text, pages):
    """(start, end, page) for line segments on the given pages (page markers '--- PAGE n ---'); long lines are
    split at '. ' + capital letter unless the period ends an abbreviation such as 'Rs.' or 'Dr.'."""
    marks = [(m.start(), int(m.group(1))) for m in re.finditer(r"--- PAGE (\d+) ---", text)] or [(0, 1)]
    out = []
    for i, (pos, pg) in enumerate(marks):
        if pages and pg not in pages:
            continue
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        for lm in re.finditer(r"[^\n]+", text[pos:end]):
            ls = pos + lm.start(); line = lm.group(0)
            cuts = [0] + [m.end() for m in re.finditer(r"\.\s+(?=[A-Z(\u2022])", line)
                          if not ABBR.search(line[:m.start() + 1])] + [len(line)]
            for a, b in zip(cuts, cuts[1:]):
                seg = line[a:b]
                s = ls + a + (len(seg) - len(seg.lstrip())); e = ls + a + len(seg.rstrip())
                if e - s >= 25 and not text[s:e].startswith("---"):
                    out.append((s, e, pg))
    return out


def main():
    qa = json.load(open(QA, encoding="utf-8"))
    v42 = json.load(open(ROOT / "data/eval/v5_www/evidence_spans/evidence_spans_V42.json"))["data"]
    df = collections.Counter()
    docs = {}
    for q in qa:
        for e in q["evidence"]:
            if e["om"] not in docs:
                docs[e["om"]] = transcript(e["om"])
    for t, _ in docs.values():
        if t:
            for w in set(re.findall(r"[a-z][a-z\-]{2,}", t.lower())):
                df[w] += 1
    N = len(docs)
    idf = lambda w: math.log((N + 1) / (df[w] + 1)) + (2.0 if w.startswith("#") else 0.0)
    out, stats = {}, collections.Counter()
    for q in qa:
        if not q["answerable"] or q["source_qid"]:
            continue
        for e in q["evidence"]:
            if v42.get(q["qid"], {}).get(e["om"], {}).get("spans"):
                continue
            text, src = docs[e["om"]]
            if not text:
                stats["no_text"] += 1
                continue
            gk = keys(q["gold_answer"] + " " + " ".join(q.get("must_have") or []))
            qk = keys(q["question"])
            cands = [(s, en, pg, sent_keys(text[s:en])) for s, en, pg in sentences(text, set(e["pages"]))]
            chosen, covered = [], set()
            for _ in range(3):
                best, bs = None, 0.0
                for c in cands:
                    if c in chosen:
                        continue
                    new = (c[3] & gk) - covered
                    sc = sum(idf(w) for w in new) + 0.3 * sum(idf(w) for w in (c[3] & qk))
                    if any(w.startswith("#") for w in new):
                        sc += 1.0
                    if sc > bs:
                        best, bs = c, sc
                if not best or bs < 3.0:
                    break
                chosen.append(best); covered |= best[3] & gk
            chosen.sort()
            spans = [{"text": text[s:en], "start": s, "end": en, "page": pg} for s, en, pg, _ in chosen]
            assert all(text[x["start"]:x["end"]] == x["text"] for x in spans)
            out.setdefault(q["qid"], {})[e["om"]] = {"spans": spans, "source": src, "method": "auto-aligned"}
            stats["pairs"] += 1; stats["with_span" if spans else "no_span"] += 1
    json.dump({"meta": {"created": "2026-12-18", "method": "automatic alignment of gold-answer key facts to sentences on "
                        "the gold pages; spans are exact substrings of the transcript (offsets as in V42); human check recommended",
                        "counts": dict(stats)}, "data": out}, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(dict(stats), "->", OUT)


if __name__ == "__main__":
    main()
