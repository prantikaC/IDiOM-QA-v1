"""Split batch1_core into six chunks, hardest first, so answers can be checked sooner (user, 2026-12-16).
Difficulty = number of the 32 v7 runs judged correct (results/v1_results_rag_scores.csv, runs_correct_of_32),
ascending; ties broken by the 27B accuracy, then qid. The full batch1_core.jsonl is moved to rag_batches/_full/
(batch files are globbed only at the top level, so it is not loaded twice). Run after s00b.
Chunks: batch1a .. batch1f (73, 73, 73, 73, 72, 72)."""
import csv, json, pathlib, shutil
R = pathlib.Path(__file__).resolve().parent
V7 = R.parent / "data/eval/v5_www/IDiOM-QA_validation_v7/analysis_2026-12-16/results/v1_results_rag_scores.csv"
src = R / "rag_batches/batch1_core.jsonl"
full = R / "rag_batches/_full"; full.mkdir(exist_ok=True)
if src.exists():
    shutil.move(src, full / src.name)
rows = [json.loads(l) for l in open(full / src.name)]
sc = {r["qid"]: r for r in csv.DictReader(open(V7, encoding="utf-8"))}
def key(q):
    s = sc[q["qid"]]
    return (float(s["runs_correct_of_32"]), float(s.get("acc_27B_%") or 0), q["qid"])
rows.sort(key=key)
n = len(rows); k = 6; sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
i = 0
for j, size in enumerate(sizes):
    part = rows[i:i + size]; i += size
    name = f"batch1{'abcdef'[j]}_core"
    with open(R / "rag_batches" / f"{name}.jsonl", "w") as fh:
        for q in part:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    c = [key(q)[0] for q in part]
    print(name, len(part), f"v7 correct-of-32 range {min(c):.0f}-{max(c):.0f}, mean {sum(c)/len(c):.1f}")
