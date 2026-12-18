"""Shared helpers: corpus pages, questions, the date filter, the LLM client and reader prompts."""
import asyncio
import base64
import json
import os
import re
from pathlib import Path

import config as C


# ---------------------------------------------------------------- I/O
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path, key="qid"):
    """IDs already written to a results file (for resuming)."""
    if not Path(path).exists():
        return set()
    return {r[key] for r in read_jsonl(path) if not r.get("error")}


# ---------------------------------------------------------------- corpus and questions
def load_pages():
    return read_jsonl(C.PAGES)


def load_ocr():
    if not C.OCR.exists():
        return {}
    return {r["pid"]: r["text"] for r in read_jsonl(C.OCR)}


def batch_files(batch="all"):
    files = sorted(C.BATCH_DIR.glob("batch*.jsonl"))
    if batch != "all":
        files = [f for f in files if f.stem.startswith(batch) or f.stem.split("_")[0] == batch]
    if not files:
        raise SystemExit(f"no batch file matches {batch!r} in {C.BATCH_DIR}")
    return files


def load_questions(batch="all"):
    qs = []
    for f in batch_files(batch):
        for r in read_jsonl(f):
            r["batch"] = f.stem.split("_")[0]
            qs.append(r)
    return qs


def eligible(page, date_asked):
    """Date filter: a page is retrievable only if its OM was issued on or before date_asked.
    OMs without a known date stay retrievable (they cannot be placed in time)."""
    d = page.get("issue_date") or ""
    return (not d) or d <= date_asked


# ---------------------------------------------------------------- LLM client (OpenAI-compatible, e.g. vLLM)
def make_client(base_url=None, api_key=None):
    from openai import AsyncOpenAI
    return AsyncOpenAI(base_url=base_url or os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
                       api_key=api_key or os.environ.get("LLM_API_KEY", "EMPTY"), timeout=600)


async def chat(client, model, messages, max_tokens=512, temperature=0.0, thinking=False, json_mode=False):
    extra = {}
    if model.lower().startswith("qwen"):
        extra["chat_template_kwargs"] = {"enable_thinking": thinking}
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = await client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens,
                                             temperature=temperature, extra_body=extra or None, **kw)
    txt = r.choices[0].message.content or ""
    # strip a thinking block if the server returned one inline
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    u = r.usage
    return txt, {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None),
                 "finish_reason": r.choices[0].finish_reason}


async def run_pool(items, worker, concurrency=16):
    """Run worker(item) for all items with bounded concurrency; exceptions are returned, not raised."""
    sem = asyncio.Semaphore(concurrency)

    async def one(it):
        async with sem:
            try:
                return await worker(it)
            except Exception as e:  # keep going; the caller records the error
                return e
    return await asyncio.gather(*(one(i) for i in items))


def image_part(png_path):
    b = base64.b64encode(Path(png_path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}


# ---------------------------------------------------------------- reader prompts (identical wording for every system)
READER_SYSTEM = (
    "You answer questions from staff and students of Indian universities and research institutes, "
    "using only the office memoranda (OMs) provided to you.\n"
    "Today's date is {date_asked}. Treat it as the date the question is asked.\n"
    "When OMs disagree, follow the most recent applicable OM issued on or before today.\n"
    "Answer strictly from the provided OMs. Every fact in your answer (amounts, dates, names, conditions) must "
    "be supported by evidence you cite from an OM; do not use outside knowledge or assumptions. If the OMs answer "
    "only part of the question, answer that part and say what cannot be found. If the provided OMs do not contain "
    "the information needed, say that the answer cannot be found in the available documents. Do not guess.\n"
    "Answer concisely and state the key facts (amounts, dates, conditions) exactly as the OMs give them.\n"
    "Cite your evidence. For each document you used, write: its document number; the OM's reference number "
    "or title exactly as printed in it; its date of issue exactly as printed in it (write \"not stated\" if the "
    "document shows no date of issue); and the paragraph(s) that support the answer, copied word for word.\n"
    'Respond with JSON only, in this form: {{"answer": "<answer>", "evidence": [{{"document": <document number>, '
    '"om": "<OM reference number or title as printed>", "issue_date": "<date of issue as printed>", '
    '"paragraph": "<supporting paragraph(s), word for word>"}}]}}. '
    "Use an empty evidence list if the answer cannot be found."
)

BILINGUAL_NOTE = ("Write the answer first in the language of the question, then give its English translation "
                  "after the label 'English:'. Keep amounts, dates, names and OM numbers exactly as the OMs give them. ")


def bilingual_note():
    """Opt-in (env IDIOM_BILINGUAL_ANSWER=1, multilingual run of 2026-12-17): ask for the answer in the question's
    language plus an English translation. Unset = every prompt is byte-identical to before."""
    return BILINGUAL_NOTE if os.environ.get("IDIOM_BILINGUAL_ANSWER") == "1" else ""


EVIDENCE_LINE = ("After the answer, list the evidence you used, one document per line, as: "
                 "Evidence [Doc n] | OM: <OM reference number or title as printed> | Issued: <date of issue as "
                 "printed, or not stated> | \"<supporting paragraph(s) copied word for word>\". ")


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%./ ]", " ", s.lower())).strip()


def quote_support(quote, text):
    """How much of the quote appears in the page OCR (1.0 = found verbatim after normalisation).
    Uses the longest matching block ratio, since OCR text is noisy."""
    import difflib
    q, t = _norm(quote), _norm(text or "")
    if not q or not t:
        return 0.0
    if q in t:
        return 1.0
    m = difflib.SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return round(m.size / len(q), 3)


_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [
    r"\b\d{1,2}\s*([./-])\s*\d{1,2}\s*\1\s*\d{4}\b(?![-/]\w)",               # 12.07.1999, 12/07/1999 (not 14/3/2008-JCA)
    r"\b\d{4}-\d{2}-\d{2}\b",                                                   # 1999-07-12
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r",?\s+\d{4}\b",           # 12th July, 1999
    r"\b" + _MON + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",                       # July 12, 1999
]


def norm_date(s):
    """Normalise a date the reader printed ('12th July 1999', '12.07.1999', 'dated 12/07/1999') to YYYY-MM-DD.
    Only full day-month-year patterns are accepted (so file numbers like 'F.No. 25-4/2007' are not dates);
    numeric dates are read day first, as Indian OMs write them. Returns None when no full date is found."""
    if not s:
        return None
    from datetime import date
    t = str(s)
    m = re.search(r"\bdated\b", t, re.I)  # 'No. X dated <date>': read the date after 'dated'
    if m:
        t = t[m.end():]
    for pat in _DATE_PATTERNS:
        m = re.search(pat, t, re.I)
        if not m:
            continue
        x = m.group(0)
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x):
                return date.fromisoformat(x).isoformat()
            if re.fullmatch(r"\d{1,2}\s*([./-])\s*\d{1,2}\s*\1\s*\d{4}", x):
                d, mth, y = (int(v) for v in re.findall(r"\d+", x))
                return date(y, mth, d).isoformat()
            from dateutil import parser as dp
            x = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", x, flags=re.I).replace(" of ", " ")
            return dp.parse(x, dayfirst=True).date().isoformat()
        except (ValueError, OverflowError):
            continue
    return None


def attach_evidence(items, doc_pages, ocr=None):
    """items: [{document, om, issue_date, paragraph}] as the reader printed them; doc_pages: page dicts in the
    order shown to the reader (1-based numbers). The reader's own OM / date / paragraph are kept as printed;
    the document number is resolved to the actual page (doc_om, doc_issue_date, page, pid) for scoring only,
    with paragraph_in_ocr (share of the paragraph found on the page OCR) and date_match (printed date ==
    the page's issue date; None when the OM has no issue date)."""
    out = []
    for it in items:
        rec = {"document": it.get("document"), "om": it.get("om"), "issue_date": it.get("issue_date"),
               "paragraph": it.get("paragraph", "")}
        # small readers print "Document 1" or "[Doc 1]" instead of 1: take the first integer
        mnum = re.search(r"\d+", str(it.get("document") or ""))
        try:
            p = doc_pages[int(mnum.group(0)) - 1]
            if int(mnum.group(0)) < 1:
                raise IndexError
            if isinstance(p, list):   # document = several pages of one OM: the page that best holds the quote
                p = max(p, key=lambda x: quote_support(rec["paragraph"], (ocr or {}).get(x["pid"], ""))) \
                    if ocr is not None and rec["paragraph"] else p[0]
        except (AttributeError, ValueError, IndexError, TypeError):
            rec.update(doc_om=None, doc_issue_date=None, page=None, pid=None)
            out.append(rec)
            continue
        rec.update(document=int(mnum.group(0)), doc_om=p["om"], doc_issue_date=p.get("issue_date") or None,
                   page=p["page"], pid=p["pid"])
        printed = norm_date(rec["issue_date"])
        rec["issue_date_norm"] = printed
        rec["date_match"] = (printed == rec["doc_issue_date"]) if rec["doc_issue_date"] else None
        if ocr is not None:
            rec["paragraph_in_ocr"] = quote_support(rec["paragraph"], ocr.get(p["pid"], ""))
        out.append(rec)
    return out


def parse_reader_json(txt):
    """Parse the single-pass reader's JSON; falls back to the raw text as the answer."""
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        for loader in (json.loads, __import__("ast").literal_eval):
            try:
                d = loader(m.group(0))
                ev = [{"document": e.get("document"), "om": str(e.get("om", "") or ""),
                       "issue_date": str(e.get("issue_date", "") or ""),
                       "paragraph": str(e.get("paragraph", e.get("quote", "")) or "")}
                      for e in d.get("evidence", []) if isinstance(e, dict)]
                return str(d.get("answer", "")).strip(), ev, True
            except Exception:
                continue
    # Output cut off at max_tokens (small readers copy long paragraphs): keep the answer string and every complete
    # evidence object. parsed stays False so these rows remain countable.
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', txt, re.S)
    if m:
        try:
            ans = json.loads('"' + m.group(1) + '"')
        except Exception:
            ans = m.group(1)
        ev = []
        for o in re.findall(r"\{[^{}]*\}", txt[m.end():], re.S):
            try:
                e = json.loads(o)
            except Exception:
                continue
            if isinstance(e, dict) and "document" in e:
                ev.append({"document": e.get("document"), "om": str(e.get("om", "") or ""),
                           "issue_date": str(e.get("issue_date", "") or ""),
                           "paragraph": str(e.get("paragraph", e.get("quote", "")) or "")})
        return ans.strip(), ev, False
    return txt.strip(), [], False


def parse_evidence_lines(txt):
    """Parse 'Evidence [Doc n] | OM: ... | Issued: ... | "paragraph"' lines (agentic systems).
    Returns (answer_without_evidence, [{document, om, issue_date, paragraph}]). Missing fields stay empty."""
    ev = []
    for n, body in re.findall(r'Evidence\s*\[\s*Doc\s*(\d+)\s*\]\s*[:|]?\s*(.*?)\s*(?=\n\s*Evidence\s*\[|$)', txt, re.S):
        f = [x.strip() for x in body.split("|")]
        om = next((x.split(":", 1)[1].strip() for x in f if re.match(r"OM\s*:", x, re.I)), "")
        dt = next((x.split(":", 1)[1].strip() for x in f if re.match(r"Issued\s*:", x, re.I)), "")
        rest = [x for x in f if not re.match(r"(OM|Issued)\s*:", x, re.I)]
        ev.append({"document": int(n), "om": om, "issue_date": dt,
                   "paragraph": " | ".join(rest).strip().strip('"').strip()})
    ans = re.split(r"\n?\s*Evidence\s*\[\s*Doc", txt, maxsplit=1)[0].strip()
    return ans, ev


_OM_PAGES = None


def om_pages():
    """om -> {page number: page dict} over the whole corpus."""
    global _OM_PAGES
    if _OM_PAGES is None:
        _OM_PAGES = {}
        for p in load_pages():
            _OM_PAGES.setdefault(p["om"], {})[p["page"]] = p
    return _OM_PAGES


def sibling_pages(page):
    """Pages to show together with a retrieved page (document-aware rerun): the whole OM if it has at most
    C.DOC_WHOLE_MAX_PAGES pages, else the previous and next page. The retrieved page comes first."""
    pages = om_pages()[page["om"]]
    n = len(pages)
    want = range(1, n + 1) if n <= C.DOC_WHOLE_MAX_PAGES else (page["page"] - 1, page["page"] + 1)
    return [page] + [pages[x] for x in want if x in pages and x != page["page"]]


def page_budget(q):
    """Single-pass reader page budget for question q: C.LONG_PAGE_BUDGET in the long-evidence batch, else C.PAGE_BUDGET."""
    return C.LONG_PAGE_BUDGET if (q.get("long_evidence") or q.get("batch") == C.LONG_BATCH) else C.PAGE_BUDGET


def vrag_max_images(q):
    return C.LONG_VRAG_MAX_IMAGES if (q.get("long_evidence") or q.get("batch") == C.LONG_BATCH) else C.VRAG_MAX_IMAGES


def doc_groups(ranked_pids, by_pid, budget=None):
    """Walk the page ranking; each page adds itself and its sibling pages until `budget` pages.
    Returns [[page dicts of one OM, in page order], ...] in the rank order of each OM's first page."""
    budget = budget or C.PAGE_BUDGET
    groups, order, total = {}, [], 0
    for pid in ranked_pids:
        for p in sibling_pages(by_pid[pid]):
            if total >= budget:
                break
            g = groups.setdefault(p["om"], {})
            if not g:
                order.append(p["om"])
            if p["page"] not in g:
                g[p["page"]] = p
                total += 1
        if total >= budget:
            break
    return [[groups[om][x] for x in sorted(groups[om])] for om in order]


def page_header(i, page):
    # No OM name or issue date here: the reader must read both from the document itself and print them.
    # Document-aware rerun: one document number per OM, and the OM's page count.
    return f"[Document {i}] page {page['page']} of {len(om_pages()[page['om']])}"


def reader_messages(question, date_asked, pages, modality, ocr=None):
    """pages: list of documents in rank order; a document is a page dict or a list of page dicts of one OM
    (document-aware rerun). modality: 'text' (OCR) or 'vision' (page images)."""
    sys = READER_SYSTEM.format(date_asked=date_asked) + ("\n" + bilingual_note() if bilingual_note() else "")
    parts = []
    for i, grp in enumerate(pages, 1):
        for p in (grp if isinstance(grp, list) else [grp]):
            if modality == "text":
                txt = (ocr or {}).get(p["pid"], "")[: C.MAX_PAGE_CHARS]
                parts.append({"type": "text", "text": f"{page_header(i, p)}\n{txt}\n"})
            else:
                parts.append({"type": "text", "text": page_header(i, p)})
                parts.append(image_part(C.WORK / p["png"]))
    if not pages:
        parts.append({"type": "text", "text": "(No documents were retrieved.)"})
    parts.append({"type": "text", "text": f"\nQuestion: {question}\nRespond with the JSON object only."})
    if modality == "text":  # plain string content for text-only requests
        parts = "\n".join(x["text"] for x in parts)
    return [{"role": "system", "content": sys}, {"role": "user", "content": parts}]


def model_tag(model):
    return re.sub(r"[^A-Za-z0-9.]+", "-", model.split("/")[-1]).lower()
