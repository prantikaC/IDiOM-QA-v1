"""Step 2: Tesseract OCR of every page image -> work/ocr.jsonl ({pid, text}).

The text-reading systems (T1-T4) read this OCR, never the clean transcripts.
"""
import argparse
import json
from multiprocessing import Pool

import pytesseract
from PIL import Image

import config as C
from common import load_pages, read_jsonl


def ocr_one(p):
    pytesseract.pytesseract.tesseract_cmd = C.TESSERACT_CMD
    txt = pytesseract.image_to_string(Image.open(C.WORK / p["png"]), lang=C.OCR_LANG)
    return {"pid": p["pid"], "text": txt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pages = load_pages()
    done = {r["pid"] for r in read_jsonl(C.OCR)} if C.OCR.exists() else set()
    todo = [p for p in pages if p["pid"] not in done]
    print(f"OCR ({C.OCR_LANG}): {len(todo)} pages to do, {len(done)} done")
    with Pool(a.workers) as pool, open(C.OCR, "a", encoding="utf-8") as f:
        for i, r in enumerate(pool.imap_unordered(ocr_one, todo), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(i, flush=True)
    print("done")


if __name__ == "__main__":
    main()
