"""Paths and settings for the IDiOM-QA WWW RAG experiments.

Every path can be overridden with an environment variable, so the same code
runs on the L40S server and on the A100 machine.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Inputs
DATA = Path(os.environ.get("IDIOM_DATA", ROOT.parent / "data/eval/v5_www"))
TOOL_HTML = Path(os.environ.get("IDIOM_TOOL_HTML", DATA / "IDiOM-QA_validation_v7/IDiOM-QA_validation_v7.html"))
PDF_ROOT = Path(os.environ.get("IDIOM_PDF_ROOT", DATA / "IDiOM-QA_validation_v7"))  # OM paths are "pdfs/<inst>/<file>.pdf"
_local_batches = ROOT / "rag_batches"  # copy shipped inside the package (used on the A100 machine)
BATCH_DIR = Path(os.environ.get("IDIOM_BATCHES", _local_batches if _local_batches.exists() else DATA / "rag_batches"))

# Outputs (indexes, retrieval runs, answers)
WORK = Path(os.environ.get("RAG_WORK", ROOT / "work"))
PAGES = WORK / "pages.jsonl"
PAGE_IMG_DIR = WORK / "page_images"
OCR = WORK / "ocr.jsonl"
COLQWEN_EMB = WORK / "colqwen_pages.pt"
BGE_EMB = WORK / "bge_m3_pages.npy"
RETRIEVAL_DIR = WORK / "retrieval"
GRAPH_DIR = WORK / "graph"
ANSWER_DIR = WORK / "answers"
JUDGE_DIR = WORK / "judge"

# Models
COLQWEN_MODEL = os.environ.get("COLQWEN_MODEL", "vidore/colqwen2.5-v0.2")
BGE_MODEL = os.environ.get("BGE_MODEL", "BAAI/bge-m3")
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", str(Path.home() / ".venvs/tess/bin/tesseract"))
OCR_LANG = os.environ.get("OCR_LANG", "eng")

# Page rendering: 144 dpi gives ~1190x1684 px for A4, readable for the VLM reader
RENDER_DPI = int(os.environ.get("RENDER_DPI", 144))

# Retrieval
# Pages given to the single-pass readers. 10 = ViDoRAG's default topk (eval.py / search_engine.py: GMM keeps
# 5..topk pages per retriever, so hybrid passes up to 20). HippoRAG 2's qa_top_k (default 5) is raised to the
# same 10 so naive and graph see equal page budgets; k=5 would cap 19 of 617 answerable questions whose
# gold evidence spans 6+ pages (k=10 leaves 6). Agents keep their repos' 3 pages per search.
TOP_K = 10           # v7 runs; kept for ViDoRAG's GMM selection (HYBRID_TOPK) and the record

# ---- Document-aware rerun (2026-12-16). Retrieval still ranks single pages (unchanged), but every system's
# reader now gets whole short OMs: each retrieved page brings the other pages of its OM if the OM has at most
# DOC_WHOLE_MAX_PAGES pages, else its previous and next page. Pages are added in rank order until PAGE_BUDGET.
# Why: in the v7 runs page 2 of two-page notices (annexures with fellowship, qualifications, how to apply)
# carries no title / advertisement number, so it ranked 17 to >50 while page 1 ranked 1-7.
PAGE_BUDGET = 10             # pages shown to single-pass readers (2026-12-16 evening: 20 -> 10 except the long batch, for run time)
# Long-evidence batch (questions whose gold evidence spans > LONG_GOLD_PAGES pages, rag_batches/batch0long_*.jsonl)
# keeps 20 pages / 20 VRAG images; every other question needs <= 4 gold pages, which fit in 10.
LONG_BATCH = "batch0long"
LONG_GOLD_PAGES = 4
LONG_PAGE_BUDGET = 20
LONG_VRAG_MAX_IMAGES = 20
DOC_WHOLE_MAX_PAGES = 3      # 244 of 268 OMs
HYBRID_TOPK = 10             # ViDoRAG GMM topk as before (selects 6-20 pages); expansion then fills to PAGE_BUDGET
AGENT_SEARCH_PAGE_BUDGET = 6 # Search-R1: pages returned per search after expansion (3 hits + their sibling pages)
VRAG_MAX_IMAGES = 10         # VRAG: siblings are skipped once 10 images were sent (20 in the long batch); <= 24 per prompt (server limit)
READER_MAX_TOKENS = 2048     # was 1024: 117 incomplete answers on the hard set were cut off
RANK_DEPTH = 50      # depth stored in retrieval runs, for Recall@k / nDCG
RRF_K = 60           # reciprocal-rank-fusion constant (Cormack et al., 2009)

# HippoRAG 2 defaults (OSU-NLP-Group/HippoRAG @ d5c8329, src/hipporag/utils/config_utils.py)
HIPPO_LINKING_TOP_K = 5
HIPPO_PASSAGE_NODE_WEIGHT = 0.05
HIPPO_DAMPING = 0.5
HIPPO_SYNONYM_THRESHOLD = 0.8
HIPPO_SYNONYM_TOPK = 2047
HIPPO_SYNONYM_MAX_NN = 100

# Reader text budget per OCR page (characters); OCR pages are ~2-4k chars
MAX_PAGE_CHARS = 6000

# Serving limits (passed to `vllm serve`, see run docs): hybrid vision can send 20 page images
# (~2.0-2.6k tokens each at 144 dpi), so the context is 65,536 and up to 24 images per prompt.
MAX_MODEL_LEN = 65536
MAX_IMAGES_PER_PROMPT = 24
