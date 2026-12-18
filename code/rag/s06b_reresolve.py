"""Re-parse and re-resolve the evidence of single-pass answer files (naive/hybrid/graph) from their stored raw output.

Needed after two parsing fixes in common.py (2026-12-16): (1) attach_evidence reads the first integer of the printed
document field ("Document 1" -> 1); (2) parse_reader_json keeps the answer and the complete evidence objects of
output cut off at max_tokens. No model is called: the reader's raw text and the pages shown (pids, in order) are
stored in every row. Agent files (search_r1, vrag) are left unchanged. The original file is copied to work/old/.

    python s06b_reresolve.py work/answers/naive_text_qwen3.5-9b.jsonl [...]      # or no argument = all single-pass files
"""
import glob, json, shutil, sys
from pathlib import Path
from common import attach_evidence, load_ocr, load_pages, parse_reader_json

files = sys.argv[1:] or [f for f in sorted(glob.glob("work/answers/*.jsonl"))
                         if Path(f).name.split("_")[0] in ("naive", "hybrid", "graph")]
by_pid = {p["pid"]: p for p in load_pages()}
ocr = load_ocr()
old = Path("work/old/before_reresolve"); old.mkdir(parents=True, exist_ok=True)
for f in files:
    rows = [json.loads(l) for l in open(f)]
    shutil.copy2(f, old / Path(f).name)
    before = sum(1 for r in rows for e in (r.get("evidence") or []) if e.get("doc_om"))
    for r in rows:
        if "raw" not in r or "pids" not in r:
            continue
        ans, ev, parsed = parse_reader_json(r["raw"] or "")
        r.update(answer=ans, parsed=parsed, evidence=attach_evidence(ev, [by_pid[p] for p in r["pids"]], ocr))
    with open(f + ".tmp", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(f + ".tmp").replace(f)
    after = sum(1 for r in rows for e in (r.get("evidence") or []) if e.get("doc_om"))
    print(f"{f}: rows {len(rows)}, resolved citations {before} -> {after}, "
          f"unparsed {sum(1 for r in rows if not r.get('parsed'))}, empty answers {sum(1 for r in rows if not r.get('answer'))}")
