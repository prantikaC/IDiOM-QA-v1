"""Build the IDiOM-QA 1.0 release folder (580 questions: the 500 evaluated English items + 80 Hindi/Bengali
versions of 40 of them). Read-only on every source; writes only into the output folder.

usage: python scripts/make_release_1_0.py [--out IDiOM-QA_release_1.0]
"""
import argparse, csv, glob, json, shutil, collections
from pathlib import Path

ROOT = Path("/home/debarshi/Prantika/IDiOM_RAG")
RAG = ROOT / "rag_www_docaware"
V5 = ROOT / "data/eval/v5_www"
PDFS = V5 / "IDiOM-QA_validation_v7"                       # pdfs/<inst>/<file>.pdf
TRANS = V5 / "IDiOM-QA_validation_v5/corpus"                # <inst>/<inst>_om_text_files/<om>.txt (+ summaries)
SPANS = V5 / "evidence_spans/evidence_spans_V42.json"
DATES = V5 / "om_issue_dates_20261214.csv"
STATS = ROOT / "www_submission/www_paper/stats"
SET500 = RAG / "work_tabs/reports/set500_qids.json"
BATCHES = ["rag_batches", "rag_batches_proposed", "rag_batches_proposed_nq16", "rag_batches_tabs", "rag_batches_multilingual"]
WORKS = ["work", "work_proposed", "work_proposed_nq16", "work_tabs", "work_multilingual"]
SYSTEMS = ["naive_text", "naive_vision", "hybrid_text", "hybrid_vision", "graph_text", "graph_vision",
           "search_r1_text", "vrag_vision", "closedbook_text", "oracle_text", "oracle_vision"]
READERS = {"qwen3.5-2b": "2b", "qwen3.5-4b": "4b", "qwen3.5-9b": "9b", "qwen3.5-27b-fp8": "27b"}
# Gold corrections made after the runs (the frozen run inputs are not edited; results were produced with the old value)
DATE_FIXES = {"B2-04": "2018-04-02"}
LONG_FIXES = {"B4-05"}  # 5 gold pages; added from the v8 tabs and run with the 10-page budget  # gold notice 3631171_Circular-DPCs is dated 2018-03-28; was 2018-03-01
RUNS = ["bm25", "bge_m3", "colqwen", "vidorag_hybrid", "graph_qwen3.5-27b-fp8"]
BODY = {"ugc": "UGC", "csir": "CSIR", "iacs": "IACS", "ju": "JU"}


def jl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def wjl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "IDiOM-QA_release_1.0"))
    out = Path(ap.parse_args().out)
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first (nothing is overwritten)")

    # ---------------- questions and labels
    Q = {}
    for bd in BATCHES:
        for f in sorted(glob.glob(str(RAG / bd / "*.jsonl"))):
            for q in jl(f):
                q["_batch"] = Path(f).stem
                Q[q["qid"]] = q
    for fn in ["labels_added_items.csv", "labels_hard_items.csv"]:
        for r in csv.DictReader(open(STATS / fn, encoding="utf-8")):
            Q[r["qid"]]["answer_type"] = r["info_need"]
            Q[r["qid"]]["reasoning"] = r["reasoning"]
    keep = json.load(open(SET500))["kept"]
    ml = sorted([k for k, q in Q.items() if q.get("source_qid")], key=lambda k: (k[:2] != "HI", int(k[3:])))
    ids = keep + ml
    assert len(ids) == 580 and len(set(ids)) == 580
    for q in Q.values():
        if q["answerable"] and q.get("scope") not in ("Single-document", "Multi-document"):
            q["scope"] = "Multi-document" if len({e["om"] for e in q["evidence"]}) > 1 else "Single-document"
    for k in ml:
        s = Q[Q[k]["source_qid"]]
        for f in ["answer_type", "reasoning", "scope"]:
            Q[k][f] = s.get(f)

    pages = jl(RAG / "work/pages.jsonl")
    reg = collections.OrderedDict()
    for p in pages:
        reg.setdefault(p["om"], {"om": p["om"], "body": BODY[p["institute"]], "pdf": p["pdf"], "issue_date": p.get("issue_date") or "", "n_pages": 0})
        reg[p["om"]]["n_pages"] += 1
    # NQ-16's gold notice was added after the 268-document corpus was fixed; it is shipped but flagged
    extra = {"CSIR-HRDG_Fellowship_09_12_2021": {"om": "CSIR-HRDG_Fellowship_09_12_2021", "body": "CSIR",
             "pdf": "pdfs/csir/CSIR-HRDG_Fellowship_09_12_2021.pdf", "issue_date": "2021-12-09", "n_pages": 1}}
    EXTRA_PDF = RAG / "work_proposed/new_pdfs"
    spans = json.load(open(SPANS))["data"]
    AUTO = json.load(open(V5 / "evidence_spans/evidence_spans_auto_hard_2026-12-18.json"))["data"]  # scripts/align_spans_hard.py

    def clean(qid):
        q = Q[qid]
        src = Q[q["source_qid"]] if q.get("source_qid") else q
        lab = lambda v: None if v in (None, "", "—", "None") else v
        ev = []
        for e in q["evidence"]:
            sp = spans.get(src["qid"], {}).get(e["om"], {}).get("spans", []) if q["answerable"] else []
            auto = AUTO.get(src["qid"], {}).get(e["om"]) if q["answerable"] and not sp else None
            if auto:
                sp = [dict(s, auto_aligned=True, **({"offsets_into": "ocr"} if auto["source"] == "ocr" else {})) for s in auto["spans"]]
            ev.append({"om": e["om"], "pdf": "docs/" + e["pdf"], "issue_date": e.get("issue_date") or None,
                       "pages": e.get("pages", []) if q["answerable"] else [],
                       "role": "gold" if q["answerable"] else "related",
                       "spans": [{k: s[k] for k in ("text", "page", "start", "end", "auto_aligned", "offsets_into") if k in s} for s in sp]})
        mh = q.get("must_have")
        return {
            "qid": qid,
            "language": q.get("language", "hindi" if qid in ("BL-03", "BL-04") else "english"),
            "question": q["question"],
            "question_english": q.get("question_english") or None,
            "source_qid": q.get("source_qid") or None,
            "date_asked": DATE_FIXES.get(qid, q["date_asked"]),
            "answerable": bool(q["answerable"]),
            "gold_answer": q["gold_answer"],
            "must_have": (mh if isinstance(mh, list) else [mh]) if mh else None,
            "info_need": lab(q.get("answer_type")),
            "reasoning": lab(q.get("reasoning")) if q["answerable"] else None,
            "scope": lab(q.get("scope")) if q["answerable"] else None,
            "long_evidence": (src["_batch"].startswith("batch0long") or src["qid"] in LONG_FIXES) and bool(q["answerable"]),
            "bodies": sorted({BODY[e["pdf"].split("/")[1]] for e in q["evidence"]}),
            "evidence": ev,
        }

    qa = [clean(i) for i in ids]
    (out / "data/qa").mkdir(parents=True)
    json.dump(qa, open(out / "data/qa/idiom_qa_1.0.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / "data/qa/idiom_qa_1.0.csv", "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["qid", "language", "question", "question_english", "source_qid", "date_asked", "answerable", "gold_answer",
                "must_have", "info_need", "reasoning", "scope", "long_evidence", "bodies", "evidence_oms", "evidence_pages"]
        w = csv.writer(fh); w.writerow(cols)
        for r in qa:
            w.writerow([r["qid"], r["language"], r["question"], r["question_english"] or "", r["source_qid"] or "", r["date_asked"],
                        r["answerable"], r["gold_answer"], " | ".join(r["must_have"] or []), r["info_need"] or "", r["reasoning"] or "",
                        r["scope"] or "", r["long_evidence"], "|".join(r["bodies"]), "|".join(e["om"] for e in r["evidence"]),
                        "|".join(f"{e['om']}#p{p}" for e in r["evidence"] for p in e["pages"])])
    ev = {r["qid"]: r["evidence"] for r in qa}
    (out / "data/evidence").mkdir(parents=True)
    json.dump(ev, open(out / "data/evidence/evidence.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---------------- qrels and queries (answerable items, binary relevance)
    (out / "data/qrels").mkdir(parents=True)
    with open(out / "data/qrels/qrels_om.txt", "w") as a, open(out / "data/qrels/qrels_page.txt", "w") as b, \
            open(out / "data/qrels/queries.tsv", "w", encoding="utf-8") as c:
        for r in qa:
            c.write(f"{r['qid']}\t{r['date_asked']}\t{r['question'].replace(chr(9), ' ').replace(chr(10), ' ')}\n")
            if not r["answerable"]:
                continue
            for e in r["evidence"]:
                a.write(f"{r['qid']} 0 {e['om']} 1\n")
                for p in e["pages"]:
                    b.write(f"{r['qid']} 0 {e['om']}#p{p} 1\n")

    # ---------------- documents: register, PDFs, transcripts, OCR
    dates = {r["om"]: r for r in csv.DictReader(open(DATES, encoding="utf-8"))}
    kind = {o: v[0] for o, v in json.load(open(STATS / "indic_by_om.json")).items()}
    (out / "data/documents").mkdir(parents=True)
    with open(out / "data/documents/documents.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["om", "body", "pdf", "n_pages", "issue_date", "issue_date_source", "scan", "transcript", "ocr_pids", "in_corpus_268"])
        for o, d in list(reg.items()) + list(extra.items()):
            inst = d["pdf"].split("/")[1]
            w.writerow([o, d["body"], "docs/" + d["pdf"], d["n_pages"], d["issue_date"], dates.get(o, {}).get("source", ""),
                        kind.get(o, ""), f"data/documents/transcripts/{inst}/{o}.txt" if o in reg else "", f"{o}#p1..{o}#p{d['n_pages']}",
                        o in reg])
            dst = out / "docs" / d["pdf"]; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2((PDFS if o in reg else EXTRA_PDF) / d["pdf"].split("/", 1)[1] if o not in reg else PDFS / d["pdf"], dst)
            t = TRANS / inst / f"{inst}_om_text_files" / f"{o}.txt"
            if t.exists():
                td = out / "data/documents/transcripts" / inst / f"{o}.txt"; td.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(t, td)
            s = TRANS / inst / f"{inst}_oms_summary" / f"{o}_summary.txt"
            if s.exists():
                sd = out / "data/documents/summaries" / inst / f"{o}.txt"; sd.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, sd)
    wjl(out / "data/documents/ocr_pages.jsonl", [{"pid": r["pid"], "om": r["pid"].split("#")[0], "page": int(r["pid"].split("#p")[1]), "text": r["text"]}
                                                  for r in jl(RAG / "work/ocr.jsonl") + [x for x in jl(RAG / "work_proposed_nq16/ocr.jsonl") if x["pid"].split("#")[0] in extra]])

    # ---------------- results: answers + Gemma judge, retrieval runs
    idset = set(ids)
    for m, tag in READERS.items():
        for s in SYSTEMS:
            A, J = {}, {}
            for w in WORKS:
                for r in jl(RAG / w / "answers" / f"{s}_{m}.jsonl"):
                    if r["qid"] in idset and "answer" in r:
                        A[r["qid"]] = r
                for r in jl(RAG / w / "judge" / f"{s}_{m}.jsonl"):
                    if r["qid"] in idset:
                        J[r["qid"]] = r
            assert set(A) == idset and set(J) == idset, (s, m, len(A), len(J))
            rows = []
            for q in ids:
                a, j = A[q], J[q]
                rows.append({"qid": q, "system": s, "reader": f"Qwen3.5-{tag.upper()}", "answer": a["answer"],
                             "pages_shown": a.get("pids") or [], "cited_evidence": a.get("evidence"),
                             "judge": {"model": j.get("judge", "google/gemma-4-31B-it"), "correctness": j["correctness"],
                                       "refused": j["refused"], "reason": j.get("reason", "")}})
            wjl(out / "results/answers" / f"{s}__{tag}.jsonl", rows)
    for run in RUNS:
        rows = {}
        for w in WORKS:
            for r in jl(RAG / w / "retrieval" / f"{run}.jsonl"):
                if r["qid"] in idset:
                    rows.setdefault(r["qid"], r)
        assert set(rows) == idset, (run, len(rows))
        wjl(out / "results/retrieval" / f"{run}.jsonl", [rows[q] for q in ids])

    # ---------------- code
    code = out / "code"
    (code / "rag").mkdir(parents=True)
    for f in sorted(RAG.glob("*.py")) + [RAG / "run_model.sh"]:
        shutil.copy2(f, code / "rag" / f.name)
    # released copy: the 20-page budget follows the question's long_evidence flag (falls back to the batch name)
    cm = (code / "rag/common.py").read_text()
    for old, new in [('return C.LONG_PAGE_BUDGET if q.get("batch") == C.LONG_BATCH else C.PAGE_BUDGET',
                      'return C.LONG_PAGE_BUDGET if (q.get("long_evidence") or q.get("batch") == C.LONG_BATCH) else C.PAGE_BUDGET'),
                     ('return C.LONG_VRAG_MAX_IMAGES if q.get("batch") == C.LONG_BATCH else C.VRAG_MAX_IMAGES',
                      'return C.LONG_VRAG_MAX_IMAGES if (q.get("long_evidence") or q.get("batch") == C.LONG_BATCH) else C.VRAG_MAX_IMAGES')]:
        assert old in cm; cm = cm.replace(old, new)
    (code / "rag/common.py").write_text(cm)
    shutil.copytree(RAG / "vendor_hipporag2", code / "rag/vendor_hipporag2", ignore=shutil.ignore_patterns("__pycache__"))
    (code / "paper").mkdir()
    for f in ["stats_580.py", "tough_580.py", "fig_tough_580.py", "labels_added_items.csv", "labels_hard_items.csv", "indic_by_om.json"]:
        shutil.copy2(STATS / f, code / "paper" / f)
    shutil.copy2(ROOT / "www_submission/www_paper/figs/tough_27b.tex", code / "paper/tough_27b.tex")
    shutil.copy2(Path(__file__), code / "make_release_1_0.py")
    print("wrote", out, len(qa), "questions")


if __name__ == "__main__":
    main()
