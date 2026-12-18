"""Bring one model's answer files in line with the page-budget split (2026-12-16 evening, s00e_split_long.py).

Answers made under the old rule (20 pages / 20 VRAG images for every question) are kept when the new rule would
give the same input, and moved to work/old/ otherwise:
  - long-evidence questions (rag_batches/batch0long_*.jsonl): kept, batch retagged to batch0long (budget still 20);
  - Search-R1: all kept (6 pages per search, unchanged);
  - VRAG on other questions: kept if it sent <= C.VRAG_MAX_IMAGES images, else dropped (to be rerun);
  - naive / hybrid / graph on other questions: kept only if made with page_budget 10, else dropped (to be rerun).
Safe to run twice. The full original files are copied to work/old/budget_split_<time>/ first.
usage: python s00f_budget_migrate.py --model Qwen/Qwen3.5-9B
"""
import argparse
import json
import shutil
import time

import config as C
from common import model_tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    tag = model_tag(a.model)
    long_files = sorted(C.BATCH_DIR.glob(f"{C.LONG_BATCH}_*.jsonl"))
    assert long_files, "no long-evidence batch file in rag_batches/"
    long = {json.loads(l)["qid"] for f in long_files for l in open(f)}
    files = sorted(C.ANSWER_DIR.glob(f"*_{tag}.jsonl"))
    if not files:
        print("no answer files for", tag); return
    stamp = time.strftime('%Y%m%d_%H%M%S')
    root = C.WORK / "old" / f"budget_split_{stamp}"
    i = 1
    while root.exists():
        i += 1; root = C.WORK / "old" / f"budget_split_{stamp}_{i}"
    bak = root / "answers"
    bak.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, bak / f.name)
        rows = [json.loads(l) for l in open(f)]
        agent = f.name.startswith(("search_r1", "vrag"))
        keep = []
        for r in rows:
            if r["qid"] in long:
                r["batch"] = C.LONG_BATCH
                if not agent:
                    r.setdefault("page_budget", C.LONG_PAGE_BUDGET)
                keep.append(r)
            elif f.name.startswith("search_r1"):
                keep.append(r)
            elif f.name.startswith("vrag"):
                if len(r.get("pids") or []) <= C.VRAG_MAX_IMAGES:
                    keep.append(r)
            elif r.get("page_budget") == C.PAGE_BUDGET:
                keep.append(r)
        with open(f, "w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
        print(f"{f.name}: {len(rows)} -> {len(keep)} kept")
    rep = C.WORK / "reports" / tag
    if rep.exists():
        shutil.move(str(rep), str(bak.parent / f"reports_{tag}"))
    print("originals in", bak)


if __name__ == "__main__":
    main()
