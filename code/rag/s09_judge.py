"""Step 9: LLM-as-judge with Gemma-4-31B-it (a different model family from the Qwen3.5 readers).

  vllm serve google/gemma-4-31B-it --port 8100 ...
  python s09_judge.py --model google/gemma-4-31B-it --base-url http://localhost:8100/v1

Scores every answer file in work/answers/ against the gold answer:
  correctness 2 = correct and complete, 1 = partly correct / incomplete, 0 = wrong;
  refused = the system said the answer is not in the documents.
For unanswerable questions, a refusal is correct (2) and any substantive answer is wrong (0).
Writes work/judge/<answer file>.jsonl (resumable) and work/eval_answers.csv.
"""
import argparse
import asyncio
import csv
import json
import re
from collections import defaultdict

import config as C
from common import append_jsonl, chat, done_ids, load_questions, make_client, read_jsonl, run_pool

JUDGE_SYSTEM = (
    "You are a strict grader for a question-answering benchmark over Indian institutional office memoranda. "
    "Compare the system answer with the reference answer for the given question. Judge only factual content "
    "(amounts, dates, names, conditions, document identities), not style or length.")
JUDGE_USER = """Question (asked on {date_asked}): {question}

Reference answer: {gold}
{unans_note}
System answer: {answer}

Grade the system answer:
- "correctness": 2 if it states all the key facts of the reference answer correctly and adds nothing that contradicts it;
  1 if it is partly correct (some key facts right, others missing or wrong);
  0 if it is wrong, contradicts the reference, or does not answer.
- "refused": true if the system answer says the information is not available in the documents, otherwise false.
Respond with JSON only: {{"correctness": 0|1|2, "refused": true|false, "reason": "<one sentence>"}}"""
UNANS = ("Note: this question cannot be answered from the document collection. The correct behaviour is to say that "
         "the answer cannot be found; give correctness 2 for such a refusal and 0 for any substantive answer.\n")


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    d = json.loads(m.group(0))
    return int(d["correctness"]), bool(d["refused"]), str(d.get("reason", ""))


async def main_async(a):
    qs = {q["qid"]: q for q in load_questions("all")}
    client = make_client(a.base_url)
    files = sorted(C.ANSWER_DIR.glob("*.jsonl"))
    for f in files:
        out = C.JUDGE_DIR / f.name
        done = done_ids(out)
        rows = [r for r in read_jsonl(f) if "answer" in r and r["qid"] not in done]
        if not rows:
            continue
        print(f"judging {f.name}: {len(rows)}", flush=True)

        async def work(r):
            q = qs[r["qid"]]
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": JUDGE_USER.format(
                        date_asked=q["date_asked"], question=q["question"], gold=q["gold_answer"],
                        unans_note="" if q["answerable"] else UNANS, answer=r["answer"] or "(empty)")}]
            txt, _ = await chat(client, a.model, msgs, max_tokens=200)
            c, ref, why = parse(txt)
            rec = {"qid": r["qid"], "batch": r["batch"], "correctness": c, "refused": ref, "reason": why,
                   "answerable": q["answerable"], "type": q["type"], "reasoning": q["reasoning"], "judge": a.model}
            append_jsonl(out, rec)
            return rec

        await run_pool(rows, work, a.concurrency)
    summarize()


def summarize():
    rows_out = []
    for f in sorted(C.JUDGE_DIR.glob("*.jsonl")):
        J = read_jsonl(f)
        g = defaultdict(list)
        for j in J:
            g["all"].append(j)
            g[j["batch"]].append(j)
            g["answerable" if j["answerable"] else "unanswerable"].append(j)
        r = {"run": f.stem, "n": len(J)}
        for k, v in g.items():
            r[f"acc_{k}"] = sum(x["correctness"] == 2 for x in v) / len(v)
            r[f"score_{k}"] = sum(x["correctness"] for x in v) / (2 * len(v))
        ans = g.get("answerable", [])
        if ans:
            r["false_refusal"] = sum(x["refused"] for x in ans) / len(ans)
        rows_out.append(r)
    if not rows_out:
        return
    cols = ["run", "n"] + sorted({k for r in rows_out for k in r} - {"run", "n"})
    with open(C.WORK / "eval_answers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows_out:
        print(r["run"].ljust(40), f"n={r['n']} acc={r['acc_all']:.3f} score={r['score_all']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    C.JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        summarize()
    else:
        asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
