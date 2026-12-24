# IDiOM-QA 1.0

A benchmark for scope-sensitive question answering over institutional Web documents. The corpus collects 
public notices from four Indian academic bodies: the University Grants Commission (UGC), the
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

## Annotation tool

![Annotation tool](docs/img/annotation_tool.png)

## The questions

`data/qa/idiom_qa_1.0.json` (and `.csv`) holds the QA set.

## Scope sensitivity

Many notices share a template and differ only in project, scheme, exam batch or date. Of the 549 answerable
questions, 271 involve such same-template notices. In 159 of them a similar looking notice that does not apply is
available on the question's as-of date, and in 43 the similar looking notice is newer than the notice that applies. In 115
questions a newer updated version of the notice exists but was issued after the as-of date, so it must be ignored, and
in 109 the answer follows two or more dated versions of the same notice.

## Documents

- `docs/pdfs/<body>/`: the original PDFs (served by the explorer).
- `data/documents/documents.csv`: one row per notice: id, body, PDF path, page count, issue date and its
  source, and whether it is scanned or born-digital.
- `data/documents/transcripts/`: hand-checked transcriptions (YAML header with the issue date).
- `data/documents/summaries/`: one-paragraph summaries, where available.
- `data/documents/ocr_pages.jsonl`: the Tesseract OCR text of every page, which the text-reading systems use.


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

An independent human annotator re-scored 32 answers to the tough questions from the
top judge-ranked system of each of the four readers, 128 answers in total, and agreed with the LLM judge on all but 1.

## Code

- `code/rag/`: the full pipeline used for the paper (page preparation, OCR, indexing, retrieval, HippoRAG 2
  graph, answering, agents, judge and reports; `config.py` holds every setting). It expects the corpus and
  questions in its own layout; set the paths with the environment variables in `config.py`.
- `code/paper/`: the scripts behind the paper's statistics and figure.
- `code/make_release_1_0.py`: the script that built this folder.

## Maintenance
The authors will maintain IDiOM-QA through this repository. Errors can be reported as GitHub issues and will be fixed in new versions, and we plan to add more notices and questions.

## Licence

Code: MIT (`LICENSE`). Our questions, translations, answers, labels, evidence annotations, transcription
corrections, summaries, metadata, judgements and results: CC BY 4.0 (`LICENSE-DATA`). The notices themselves
were issued by UGC, CSIR, IACS and JU and remain subject to those bodies' terms. The benchmark is meant for
evaluation; it is not an up-to-date source of official policy.

## Citation

Prantika Chakraborty, Subham Adhikary, Suman Adhya and Debarshi Kumar Sanyal. IDiOM-QA: A Benchmark for
Scope-Sensitive Question Answering over Institutional Web Documents.

```bibtex
@misc{chakraborty2026idiomqa,
  title  = {{IDiOM-QA}: A Benchmark for Scope-Sensitive Question Answering over Institutional Web Documents},
  author = {Chakraborty, Prantika and Adhikary, Subham and Adhya, Suman and Sanyal, Debarshi Kumar},
  year   = {2026},
  doi    = {10.5281/zenodo.25377723},
  url    = {https://github.com/prantikaC/IDiOM-QA-v1}
}
```
