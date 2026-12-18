"""Build the question batches for the document-aware rerun (2026-12-16) from the v7 runs' batches.

batch1_core   : analysis_2026-12-16/batches/final_candidate.csv (easy questions and repeated templates removed)
                minus q458 (needs 27 pages), question/answer/date unchanged since the v7 runs.
batch2_edited : questions whose question text, date or gold answer was edited after the v7 runs (annotator v7
                combined CSV, DKS q001-q475 + Sayan rest), with the edited values. Run separately so they can be
                dropped; difficulty unknown.
Evidence pages are taken from the v7 batch rows. Where the combined CSV lists a different evidence OM set, the
CSV's OMs are used with all their pages.
"""
import json, ast, pathlib, csv
ROOT = pathlib.Path(__file__).resolve().parent
OLD = ROOT.parent / "rag_www/rag_batches"
V7 = ROOT.parent / "data/eval/v5_www/IDiOM-QA_validation_v7"
comb = {r["qid"]: r for r in csv.DictReader(open(V7 / "idiomqa_validation_v7_combined_dks_sayan_2026-12-16.csv", encoding="utf-8"))}
sets = json.load(open(V7 / "analysis_2026-12-16/question_sets.json"))
core = [r["qid"] for r in csv.DictReader(open(V7 / "analysis_2026-12-16/batches/final_candidate.csv", encoding="utf-8"))]
core = [q for q in core if q != "q458"]
pages = [json.loads(l) for l in open(ROOT / "work/pages.jsonl")]
npages = {}
for p in pages:
    npages[p["om"]] = max(npages.get(p["om"], 0), p["page"])
issue = {p["om"]: p.get("issue_date") or "" for p in pages}
old = {}
for f in sorted(OLD.glob("batch*.jsonl")):
    for l in open(f):
        q = json.loads(l); old[q["qid"]] = q

def ev_of(q):
    ev = q["evidence"]; return ast.literal_eval(ev) if isinstance(ev, str) else ev

FORCE_UNANSWERABLE = {"q371", "q384"}

def edited_row(qid):
    q, c = dict(old[qid]), comb[qid]
    q["question"], q["gold_answer"], q["date_asked"] = c["question"], c["answer"], c["date_asked"]
    if c["answerability"]:
        q["answerable"] = c["answerability"] != "unanswerable"
    if qid in FORCE_UNANSWERABLE:  # gold edited to a refusal but answerability left as answerable (user, 2026-12-16)
        q["answerable"], q["type"] = False, "Adversarial"
        q["evidence"] = [dict(e, pages=[]) for e in ev_of(q)]
    csv_oms = [o.strip() for o in c["evidence_oms"].split("|") if o.strip()]
    if csv_oms and set(csv_oms) != {e["om"] for e in ev_of(q)}:
        q["evidence"] = [{"om": o, "issue_date": issue.get(o, ""), "pages": list(range(1, npages.get(o, 1) + 1))}
                         for o in csv_oms if o in npages]
    q["edited_after_v7_runs"] = True
    return q

from s00b_overrides import apply as apply_overrides
out = {"batch1_core": [apply_overrides(dict(old[q])) for q in core],
       "batch2_edited": [edited_row(q) for q in sorted(sets["edited"] + sets["gold_changed"])]}
for name, rows in out.items():
    with open(ROOT / "rag_batches" / f"{name}.jsonl", "w") as fh:
        for r in rows:
            r = {k: v for k, v in r.items() if k != "batch"}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))
