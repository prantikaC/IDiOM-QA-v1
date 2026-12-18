"""Step 3 (GPU, ~10 min): build the page indexes.

- ColQwen2.5 multi-vector embeddings of every page image -> work/colqwen_pages.pt
- BGE-M3 dense embeddings of every page's OCR text  -> work/bge_m3_pages.npy
BM25 needs no index file (built in memory from work/ocr.jsonl).
"""
import argparse

import numpy as np
import torch
from PIL import Image

import config as C
from common import load_ocr, load_pages
from retrievers import BGEM3, ColQwen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", choices=["colqwen", "bge"], default=None)
    a = ap.parse_args()
    pages = load_pages()

    if a.only in (None, "colqwen") and not C.COLQWEN_EMB.exists():
        cq = ColQwen(a.device)
        embs = []
        for i in range(0, len(pages), 32):
            imgs = [Image.open(C.WORK / p["png"]).convert("RGB") for p in pages[i:i + 32]]
            embs.extend(cq.embed_images(imgs))
            print(f"colqwen {min(i + 32, len(pages))}/{len(pages)}", flush=True)
        torch.save(embs, C.COLQWEN_EMB)
        del cq
        torch.cuda.empty_cache()

    if a.only in (None, "bge") and not C.BGE_EMB.exists():
        ocr = load_ocr()
        if len(ocr) < len(pages):
            raise SystemExit("run s02_ocr.py first")
        bge = BGEM3(a.device)
        np.save(C.BGE_EMB, bge.embed([ocr[p["pid"]] for p in pages]))
        print("bge-m3 done")


if __name__ == "__main__":
    main()
