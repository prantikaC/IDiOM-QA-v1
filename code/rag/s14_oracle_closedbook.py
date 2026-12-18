"""Step 14: reference settings for the paper, run with the 27B reader after all system runs (2026-12-17).

  closedbook  : no documents. The reader answers from its own knowledge with a closed-book prompt (CLOSED_SYSTEM
                below, used only here). Output: work/answers/closedbook_text_<model>.jsonl
  oracle      : gold documents instead of retrieval. Same reader prompt, page labels and page budget as the
                single-pass systems (common.reader_messages, common.doc_groups, common.page_budget); only the
                page list changes. Output: work/answers/oracle_{text,vision}_<model>.jsonl
    answerable   : the gold evidence pages in evidence order, each with its sibling pages (whole OM if <= 3 pages,
                   else the adjacent pages), exactly as a retrieved page would bring them. Gold pages plus
                   siblings fit the budget for all 504 answerable items (max 20 pages, long batch).
    unanswerable : the related notices listed in the item's evidence (they contain no answer), from page 1 with
                   the same sibling rule, only if issued on or before date_asked. Tests whether the reader still
                   refuses when shown the closest notice.

  python s14_oracle_closedbook.py --setting closedbook --model Qwen/Qwen3.5-27B-FP8
  python s14_oracle_closedbook.py --setting oracle --modality text   --model Qwen/Qwen3.5-27B-FP8
  python s14_oracle_closedbook.py --setting oracle --modality vision --model Qwen/Qwen3.5-27B-FP8
  python s14_oracle_closedbook.py --report --model Qwen/Qwen3.5-27B-FP8      (proxy metrics, no LLM)

Rows have the same fields as s06_answer.py, so s09_judge.py scores them like any other answer file.
Resumable; errored questions are retried. --out-dir writes elsewhere (smoke tests).
"""
import argparse
import asyncio
import time
from pathlib import Path

import config as C
from common import (append_jsonl, attach_evidence, chat, doc_groups, done_ids, eligible, load_ocr, load_pages,
                    load_questions, make_client, model_tag, om_pages, page_budget, parse_reader_json, read_jsonl,
                    reader_messages, run_pool, bilingual_note)

CLOSED_SYSTEM = (
    "You answer questions from staff and students of Indian universities and research institutes about office "
    "memoranda (OMs), notices and circulars of Indian academic and research bodies.\n"
    "Today's date is {date_asked}. Treat it as the date the question is asked.\n"
    "No documents are provided. Answer from your own knowledge. If you do not know the answer, say that the answer "
    "cannot be found. Do not guess.\n"
    "Answer concisely and state the key facts (amounts, dates, conditions) exactly.\n"
    'Respond with JSON only, in this form: {{"answer": "<answer>"}}.'
)


def gold_order(q, by_pid):
    """Page ids to expand for the oracle, in evidence order (see module docstring)."""
    if q["answerable"]:
        return [f"{e['om']}#p{p}" for e in q.get("evidence") or [] for p in e.get("pages") or []]
    out = []
    for e in q.get("evidence") or []:
        pg = om_pages().get(e["om"], {})
        if pg and eligible(pg[min(pg)], q["date_asked"]):
            out += [pg[x]["pid"] for x in sorted(pg)]
    return out


async def main_async(a):
    pages = load_pages()
    by_pid = {p["pid"]: p for p in pages}
    ocr = load_ocr()
    qs = load_questions(a.batch)
    tag = model_tag(a.model)
    name = "closedbook_text" if a.setting == "closedbook" else f"oracle_{a.modality}"
    out = Path(a.out_dir or C.ANSWER_DIR) / f"{name}_{tag}.jsonl"
    done = done_ids(out)
    qs = [q for q in qs if q["qid"] not in done]
    if a.limit:
        qs = qs[: a.limit]
    print(f"{name}/{tag}: {len(qs)} questions to answer -> {out}", flush=True)
    client = make_client(a.base_url)

    async def work(q):
        t0 = time.time()
        rec = {"qid": q["qid"], "batch": q["batch"], "system": a.setting,
               "modality": "text" if a.setting == "closedbook" else a.modality, "model": a.model}
        if a.setting == "closedbook":
            shown = []
            msgs = [{"role": "system", "content": CLOSED_SYSTEM.format(date_asked=q["date_asked"]) + ("\n" + bilingual_note() if bilingual_note() else "")},
                    {"role": "user", "content": f"Question: {q['question']}\nRespond with the JSON object only."}]
        else:
            order = [p for p in gold_order(q, by_pid) if p in by_pid]
            shown = doc_groups(order, by_pid, page_budget(q)) if order else []
            rec["page_budget"] = page_budget(q)
            msgs = reader_messages(q["question"], q["date_asked"], shown, a.modality, ocr)
        raw, usage = await chat(client, a.model, msgs, max_tokens=a.max_tokens, json_mode=True)
        ans, ev, parsed = parse_reader_json(raw)
        rec.update(pids=[p["pid"] for g in shown for p in g], answer=ans,
                   evidence=attach_evidence(ev, shown, ocr) if shown else [], parsed=parsed, raw=raw,
                   usage=usage, seconds=round(time.time() - t0, 2))
        append_jsonl(out, rec)
        return rec

    res = await run_pool(qs, work, a.concurrency)
    errs = [(q["qid"], e) for q, e in zip(qs, res) if isinstance(e, Exception)]
    for qid, e in errs[:5]:
        print("error", qid, repr(e)[:300])
    print(f"done: {len(qs) - len(errs)} answered, {len(errs)} errors (rerun to retry)")


def report(a):
    """Proxy metrics of s13 for the three reference runs (no judge). Writes work/reports/<tag>/overall/reference.md."""
    from s13_overall_report import COLS, add, new, row
    tag = model_tag(a.model)
    qs = {q["qid"]: q for q in load_questions("all")}
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for name in ["closedbook_text", "oracle_text", "oracle_vision"]:
        f = Path(a.out_dir or C.ANSWER_DIR) / f"{name}_{tag}.jsonl"
        if not f.exists():
            continue
        st = new()
        for r in read_jsonl(f):
            add(st, qs[r["qid"]], r)
        lines.append("| " + " | ".join(str(x) for x in row(name, st, len(qs))) + " |")
    od = C.WORK / "reports" / tag / "overall"
    od.mkdir(parents=True, exist_ok=True)
    (od / "reference.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["closedbook", "oracle"])
    ap.add_argument("--modality", choices=["text", "vision"], default="text")
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", default="all")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=C.READER_MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a)
    elif not a.setting:
        ap.error("--setting is required unless --report")
    else:
        asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
