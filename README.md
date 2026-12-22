# IDiOM-QA 1.0

A benchmark for scope-sensitive question answering over institutional Web documents. The corpus has 268
public notices (522 pages) from four Indian academic bodies: the University Grants Commission (UGC), the
Council of Scientific and Industrial Research (CSIR), the Indian Association for the Cultivation of
Science (IACS) and Jadavpur University (JU). Many notices are near-identical templates that differ only in
the project, funding scheme or date, so an answer must come from the notice that applies to the question
and its as-of date.

## Explorer

`docs/index.html` is a read-only browser for the benchmark: pick a question to see its as-of date, gold answer,
labels and evidence spans next to the source notice, either as the original PDF (opened at the gold page) or as
the transcription with the spans highlighted. It has search and filters but no editing and no system scores.

The page needs the other files in `docs/`: `data.js` (questions, evidence and transcriptions) and `pdfs/` (the
notices). Opening `index.html` on its own shows no questions and no PDFs. To use it:

- **Online:** https://prantikac.github.io/IDiOM-QA-v1/ (served from `docs/`).
- **Locally:** clone the repository or download it as a ZIP, keep the folder structure, and open
  `docs/index.html` in a browser. If your browser does not show PDFs from local files, serve the folder instead:

      cd docs && python -m http.server 8000      # then open http://localhost:8000

The Transcription tab works without the PDFs. Use the arrow keys (or the prev/next buttons) to move between
questions; "open ↗" opens the current PDF in a new tab.

## Question maker tool

![Question maker tool](docs/img/question_maker.png)

## The questions

`data/qa/idiom_qa_1.0.json` (and `.csv`) holds **580 questions**:

| | Count |
|---|---|
| Answerable | 549 (289 single-document, 260 multi-document) |
| Unanswerable (the correct answer is a refusal) | 31 |
| English | 498 |
| Hindi | 42 (40 translations, plus 2 questions written in Hindi) |
| Bengali | 40 (translations) |

The 80 Hindi and Bengali translations are versions of 40 English questions in the set. Each has the same
as-of date, gold answer and evidence as its English question, which is named in `source_qid`. Users of
these notices are multilingual, so the same question can reach a system in more than one language. The
translations are separate test items, and the paper's accuracy figures count all 580.

Fields:

| Field | Meaning |
|---|---|
| `qid` | Persistent question id. `HI-*` and `BN-*` are the Hindi and Bengali translations. |
| `language` | `english`, `hindi` or `bengali` |
| `question`, `question_english` | The question; for translations, also its English text |
| `source_qid` | For translations, the English question they translate |
| `date_asked` | Simulated as-of date. Only notices issued on or before it may be used (undated notices are always available). |
| `answerable`, `gold_answer` | Gold answer; for unanswerable items it explains why the notices do not answer the question |
| `must_have` | For the later-added questions, the points a fully correct answer must contain |
| `info_need` | Factoid, Descriptive or Procedural |
| `reasoning` | Direct Lookup, Temporal, Enumerative, Inferential, Comparative, Conditional selection or Cross-reference (answerable items) |
| `scope` | Single-document or Multi-document (answerable items) |
| `long_evidence` | Gold evidence spans more than four pages; these items get a 20-page reading budget (and 20 VRAG-RL images) instead of 10 |
| `bodies` | Issuing bodies of the evidence notices |
| `evidence` | Gold notices with `pdf`, `issue_date`, gold `pages` and quoted `spans`. For unanswerable items these are related notices (`role: related`), not evidence. |

Quoted spans are given for 548 of the 549 answerable items (all except BL-05, a corpus-level question about
bilingual practice). Spans of the later-added questions and their translations were aligned automatically
(gold-answer facts matched to sentences on the gold pages) and carry `"auto_aligned": true`; they may include some
surrounding context. Span `start`/`end` are character offsets into the transcription in `data/documents/transcripts/`
(for NQ-16's extra notice, into its OCR text, marked `"offsets_into": "ocr"`).

## Documents

- `docs/pdfs/<body>/`: the original PDFs (served by the explorer).
- `data/documents/documents.csv`: one row per notice: id, body, PDF path, page count, issue date and its
  source, scanned or born-digital, and whether it is one of the 268 retrieval-corpus notices.
- `data/documents/transcripts/`: hand-checked transcriptions (YAML header with the issue date).
- `data/documents/summaries/`: one-paragraph summaries, where available.
- `data/documents/ocr_pages.jsonl`: the Tesseract OCR text of every page, which the text-reading systems use.

One extra notice, `CSIR-HRDG_Fellowship_09_12_2021`, is the gold evidence of NQ-16 and its two translations.
It is not one of the 268 corpus notices (`in_corpus_268 = False`); those three questions were run with it
added to the corpus.

## Relevance judgements

`data/qrels/qrels_om.txt` (notice level) and `qrels_page.txt` (page level) are TREC-format binary judgements
for the answerable questions. `queries.tsv` has `qid`, `date_asked` and the question. `data/evidence/evidence.json`
maps each question to its evidence notices, pages and spans.

## Results

- `results/answers/<system>__<reader>.jsonl`: the answer of every system to every question, for four Qwen3.5
  readers (2B, 4B, 9B, 27B-FP8). Each row has the pages shown to the reader, the evidence it cited, and the
  LLM judge's grade (google/gemma-4-31B-it): `correctness` 0, 1 or 2 (2 = fully correct) and `refused`.
- Systems: `naive_*` (ColQwen2.5 page retrieval), `hybrid_*` (ViDoRAG hybrid), `graph_*` (HippoRAG 2), each
  reading OCR text (`_text`) or page images (`_vision`); the agents `search_r1_text` and `vrag_vision`; and the
  references `closedbook_text`, `oracle_text` and `oracle_vision` (gold documents).
- `results/retrieval/<run>.jsonl`: ranked pages of BM25, BGE-M3, ColQwen2.5, the ViDoRAG hybrid and HippoRAG 2.

Note on B2-04: its `date_asked` was corrected from 2018-03-01 to 2018-04-02 after the runs, because its gold
notice (`3631171_Circular-DPCs`) is dated 2018-03-28. The released answers and retrieval runs for B2-04 were produced
with the old date, when the gold notice was filtered out, so they are not valid for this item.

`python code/evaluate.py` (run from this folder) recomputes the paper's answering and retrieval tables from
these files.

## Code

- `code/rag/`: the full pipeline used for the paper (page preparation, OCR, indexing, retrieval, HippoRAG 2
  graph, answering, agents, judge and reports; `config.py` holds every setting). It expects the corpus and
  questions in its own layout; set the paths with the environment variables in `config.py`.
- `code/paper/`: the scripts behind the paper's statistics and figure.
- `code/make_release_1_0.py`: the script that built this folder.

## Licence

Code: MIT (`LICENSE`). Our questions, translations, answers, labels, evidence annotations, transcription
corrections, summaries, metadata, judgements and results: CC BY 4.0 (`LICENSE-DATA`). The notices themselves
were issued by UGC, CSIR, IACS and JU and remain subject to those bodies' terms. The benchmark is meant for
evaluation; it is not an up-to-date source of official policy.

## Citation

See `CITATION.cff`.
