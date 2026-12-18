"""Step 0: build the question batches from the annotator's v7 validation export.

  python s00_build_batches.py --csv ../data/eval/v5_www/IDiOM-QA_validation_v7/idiomqa_validation_v7_annotator_2026-12-15_123114.csv \
      --base ../data/eval/v5_www/rag_batches/old_2026-12-15

Rules (user, 2026-12-15):
  * question / answer: the annotator's new text where it was edited (question_edited / answer_changed = yes),
    otherwise the old text (unedited and only-checked items keep the original QA);
  * date_asked: final_date_asked where date_edited = yes, otherwise the original date_asked;
  * type / answer type / scope / reasoning: the annotator's new value where one was set, otherwise the old one;
  * questions with decision = Discard are dropped;
  * answerable stays as in the base batches: the annotator's "answerability" column is a rating, and IIT
    questions stay refusals (q031 is rated "answerable" but its gold answer is a refusal);
  * evidence OMs and pages come from the base batches (built from the evidence spans); each OM's issue date is
    taken from work/pages.jsonl (printed or stamped date, else handwritten signature date, else blank).
Batch membership (run order) is kept from the base batches, except that every unanswerable question moves to
a last batch of its own, batch5_unanswerable (user, 2026-12-15); batch2 then holds the enumerative questions only.
Writes rag_batches/ here and a copy under the data folder (--mirror); old batch*.jsonl files there are replaced.
"""
import argparse
import csv
import json
from pathlib import Path

import config as C
from common import load_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--base", required=True, help="folder with the previous batch*.jsonl files")
    ap.add_argument("--out", default=str(C.ROOT / "rag_batches"))
    ap.add_argument("--mirror", default=str(C.DATA / "rag_batches"))
    a = ap.parse_args()

    with open(a.csv, encoding="utf-8-sig", newline="") as fh:
        rows = {r["qid"]: r for r in csv.DictReader(fh)}
    om_date = {p["om"]: p.get("issue_date") or "" for p in load_pages()}

    stats = {"questions": 0, "dropped": [], "q_edited": 0, "a_edited": 0, "date_edited": 0, "meta_edited": 0}
    outs = {}
    for f in sorted(Path(a.base).glob("batch*.jsonl")):
        out = []
        for line in open(f, encoding="utf-8"):
            q = json.loads(line)
            r = rows[q["qid"]]
            if r["decision"].strip() == "Discard":
                stats["dropped"].append(q["qid"])
                continue
            qe = r["question_edited"] == "yes" and r["new_question"].strip()
            ae = r["answer_changed"] == "yes" and r["new_answer"].strip()
            de = r["date_edited"] == "yes" and r["final_date_asked"].strip()
            new = dict(q)
            new["question"] = r["new_question"].strip() if qe else r["old_question"].strip()
            new["gold_answer"] = r["new_answer"].strip() if ae else r["old_answer"].strip()
            new["date_asked"] = r["final_date_asked"].strip() if de else r["date_asked"].strip()
            for key, col in (("type", "type"), ("answer_type", "axis1"), ("scope", "axis2"), ("reasoning", "axis3")):
                nv = r.get("new_" + col, "").strip()
                if nv and nv != r.get("old_" + col, "").strip():
                    new[key] = nv
                    stats["meta_edited"] += 1
            new["evidence"] = [dict(e, issue_date=om_date.get(e["om"], e.get("issue_date", ""))) for e in q["evidence"]]
            new["edited"] = {"question": bool(qe), "answer": bool(ae), "date_asked": bool(de)}
            stats["q_edited"] += bool(qe and new["question"] != q["question"])
            stats["a_edited"] += bool(ae and new["gold_answer"] != q["gold_answer"])
            stats["date_edited"] += bool(de and new["date_asked"] != q["date_asked"])
            late = [e["om"] for e in new["evidence"] if e["issue_date"] and e["issue_date"] > new["date_asked"]]
            if late:
                print("WARNING", q["qid"], "evidence issued after date_asked:", late)
            out.append(new)
            stats["questions"] += 1
        outs[f.name] = out

    # unanswerable questions run last, as their own batch
    unans = [q for out in outs.values() for q in out if not q["answerable"]]
    outs = {name.replace("_unanswerable", ""): [q for q in out if q["answerable"]] for name, out in outs.items()}
    outs["batch5_unanswerable.jsonl"] = unans

    for d in {a.out, a.mirror}:
        Path(d).mkdir(parents=True, exist_ok=True)
        for old in Path(d).glob("batch*.jsonl"):
            old.unlink()
        for name, out in outs.items():
            with open(Path(d) / name, "w", encoding="utf-8") as fh:
                for q in out:
                    fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    print({k: (v if k != "dropped" else ", ".join(v)) for k, v in stats.items()})
    for name, out in outs.items():
        print(name, len(out), "unanswerable:", sum(not q["answerable"] for q in out))


if __name__ == "__main__":
    main()
