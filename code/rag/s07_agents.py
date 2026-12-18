"""Step 7: agentic systems (prompted reproductions on the shared Qwen3.5 backbone; no RL checkpoints).

DOCUMENT-AWARE RERUN (2026-12-16): a search hit brings the other pages of its OM (whole OM if <= 3 pages, else
the previous and next page). Search-R1 gets up to C.AGENT_SEARCH_PAGE_BUDGET = 6 pages per search instead of 3;
VRAG shows the new page plus its unseen sibling pages in the same turn (images capped, see C.VRAG_MAX_IMAGES).
Page labels read "OM page p of N".

  python s07_agents.py --system search_r1 --model Qwen/Qwen3.5-2B --batch batch1   # T4, reads OCR text
  python s07_agents.py --system vrag      --model Qwen/Qwen3.5-2B --batch batch1   # V4, reads page images

T4 = Search-R1 (Jin et al., 2025), from PeterGriffinJin/Search-R1 @ 598e61b, infer.py:
     verbatim prompt; generate until </search>; search top-3; append
     "\\n\\n{output}<information>{results}</information>\\n\\n"; results formatted "Doc i(Title: ...) text".
V4 = VRAG-RL (Wang et al., 2025), from Alibaba-NLP/VRAG @ 3cc25fb, demo/vrag_agent.py:
     verbatim prompt; multi-turn chat; <search> adds the first not-yet-seen of the top-3 pages as an image;
     <bbox>[x1,y1,x2,y2]</bbox> crops the last image (56 px padding); images resized to 256-512 x 28 x 28 pixels;
     at most 10 steps, then "please answer the question now ..."; invalid actions get the repo's retry message.
Shared adaptations (disclosed): every retrieved page is labelled "Doc n" (Search-R1 numbers documents across
searches; VRAG-RL gets a one-line label before each image) and the final answer must list evidence lines
'Evidence [Doc n] | OM: ... | Issued: ... | "paragraph"' (the reader prints the OM reference and issue date it
reads on the page; page labels carry no OM name or date), Doc n mapped afterwards to the page for scoring; the search engine is ColQwen2.5 over OM pages restricted to pages issued on or
before date_asked; one line giving today's date and the refusal rule is added to both prompts; greedy decoding
(the repos sample at temperature 0.7 / default); Search-R1 is capped at 6 searches (the repo loops unboundedly).
"""
import argparse
import asyncio
import json
import math
import re
import time
from io import BytesIO

import numpy as np
from PIL import Image

import config as C
from common import (append_jsonl, bilingual_note, attach_evidence, done_ids, eligible, load_ocr, load_pages, load_questions, om_pages, sibling_pages, vrag_max_images,
                    make_client, model_tag, parse_evidence_lines, run_pool)

DATE_LINE = ("Today's date is {date}; the search engine only returns office memoranda issued on or before this date. "
             "When documents disagree, follow the most recent applicable one issued on or before today. "
             "Answer strictly from the retrieved documents. Every fact in your answer (amounts, dates, names, conditions) "
             "must be supported by evidence you cite from an office memorandum; do not use outside knowledge or "
             "assumptions. If the documents answer only part of the question, answer that part and say what cannot be "
             "found. If the documents do not contain the answer, answer that it cannot be found in the available "
             "documents. Do not guess. "
             "Inside <answer> and </answer>, after the answer, list the evidence you used, one per line, as: "
             "Evidence [Doc n] | OM: <OM reference number or title as printed> | Issued: <date of issue as printed, "
             "or not stated> | \"<supporting paragraph(s) copied word for word>\". ")

# ---- Search-R1 (infer.py), verbatim
SR1_PROMPT = ("Answer the given question. "
              "You must conduct reasoning inside <think> and </think> first every time you get new information. "
              "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. "
              "You can search as many times as your want. "
              "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. "
              "{date_line}Question: {question}\n")
SR1_TEMPLATE = "\n\n{output_text}<information>{search_results}</information>\n\n"
SR1_MAX_SEARCH = 6

# ---- VRAG-RL (demo/vrag_agent.py), verbatim
VRAG_PROMPT = ("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. "
               "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and user will return the searched results. "
               "Every time you retrieve an image, you have the option to crop it to obtain a clearer view, the format for coordinates is <bbox>[x1, y1, x2, y2]</bbox>. "
               "You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
               "For example, <answer> Beijing </answer>. {date_line}Question: {question}\n")
VRAG_INVALID = ("Your previous action is invalid. You must conduct reasoning inside <think> and </think> first every time you get new information. "
                "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and user will return the searched results. "
                "Every time you retrieve an image, you have the option to crop it to obtain a clearer view, the format for coordinates is <bbox>[x1, y1, x2, y2]</bbox>. "
                "You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
                "For example, <answer> Beijing </answer>. Please try again.")
VRAG_MAX_STEPS = 10
MAX_PIXELS, MIN_PIXELS = 512 * 28 * 28, 256 * 28 * 28


class DateFilteredColQwen:
    def __init__(self, device):
        from retrievers import ColQwen
        self.cq = ColQwen(device).load_index()
        self.pages = load_pages()

    def search(self, query, date_asked, k=3):
        s = self.cq.scores([query])[0]
        mask = np.array([eligible(p, date_asked) for p in self.pages])
        s = np.where(mask, s, -np.inf)
        return [self.pages[i] for i in np.argsort(-s)[:k] if mask[i]]


def last_tag(text, tag):
    m = re.findall(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m[-1].strip() if m else None


# ------------------------------------------------------------------ T4: Search-R1
async def run_search_r1(q, ctx):
    client, model, tok, engine, ocr = ctx["client"], ctx["model"], ctx["tok"], ctx["engine"], ctx["ocr"]
    user = SR1_PROMPT.format(date_line=DATE_LINE.format(date=q["date_asked"]) + bilingual_note(), question=q["question"].strip())
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
    trace, pids, searches = [], [], 0
    shown = []  # pages in the order they were numbered Doc 1, Doc 2, ...
    while True:
        r = await client.completions.create(model=model, prompt=prompt, max_tokens=1024, temperature=0.0,
                                            stop=["</search>"], extra_body={"include_stop_str_in_output": True})
        out = r.choices[0].text
        trace.append(out)
        ans = last_tag(out, "answer")
        if ans is not None:
            return ans, pids, trace, searches, shown
        query = last_tag(out, "search")
        if query is None or searches >= SR1_MAX_SEARCH or r.choices[0].finish_reason == "length":
            if searches >= SR1_MAX_SEARCH or query is None:
                # no search and no answer (or search budget used): ask once for the final answer
                prompt += out + "\n\n<answer>"
                r = await client.completions.create(model=model, prompt=prompt, max_tokens=512, temperature=0.0,
                                                    stop=["</answer>"])
                trace.append("<answer>" + r.choices[0].text)
                return r.choices[0].text.strip(), pids, trace, searches, shown
        hits = engine.search(query, q["date_asked"], k=3)
        searches += 1
        docs = ""
        # document-aware rerun: each hit brings its OM's sibling pages, up to C.AGENT_SEARCH_PAGE_BUDGET per search
        exp = []
        for h in hits:
            for p in sibling_pages(h):
                if len(exp) < C.AGENT_SEARCH_PAGE_BUDGET and p["pid"] not in {x["pid"] for x in exp}:
                    exp.append(p)
        for p in exp:
            pids.append(p["pid"])
            shown.append(p)
            text = ocr.get(p["pid"], "")[: C.MAX_PAGE_CHARS]
            docs += f"Doc {len(shown)}(Title: OM page {p['page']} of {len(om_pages()[p['om']])}) {text}\n"
        prompt += SR1_TEMPLATE.format(output_text=out, search_results=docs)


# ------------------------------------------------------------------ V4: VRAG-RL
def process_image(image):
    if image.width * image.height > MAX_PIXELS:
        f = math.sqrt(MAX_PIXELS / (image.width * image.height))
        image = image.resize((int(image.width * f), int(image.height * f)))
    if image.width * image.height < MIN_PIXELS:
        f = math.sqrt(MIN_PIXELS / (image.width * image.height))
        image = image.resize((int(image.width * f), int(image.height * f)))
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = BytesIO()
    image.save(buf, format="JPEG")
    import base64
    return image, "data:image;base64," + base64.b64encode(buf.getvalue()).decode()


async def run_vrag(q, ctx):
    client, model, engine = ctx["client"], ctx["model"], ctx["engine"]
    prompt = VRAG_PROMPT.format(date_line=DATE_LINE.format(date=q["date_asked"]) + bilingual_note(), question=q["question"])
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    raws, inputs, seen, pids, trace = [], [], [], [], []
    shown = []  # Doc n = n-th retrieved page
    nimg = 0    # images sent so far (server limit 24 per prompt)
    steps = VRAG_MAX_STEPS
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if model.lower().startswith("qwen") else None
    while True:
        r = await client.chat.completions.create(model=model, messages=messages, max_tokens=1024, temperature=0.0,
                                                 extra_body=extra)
        content = r.choices[0].message.content or ""
        trace.append(content)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": content}]})
        m = re.search(r"<(search|answer|bbox)>(.*?)</\1>", content, re.S)
        action, arg = (m.group(1), m.group(2).strip()) if m else (None, "")
        if action == "answer":
            return arg, pids, trace, steps, shown
        if steps == 0:
            return "Sorry, I can not retrieval something about the question.", pids, trace, steps, shown  # repo's message
        user_content = None
        if action == "search":
            hits = engine.search(arg, q["date_asked"], k=3)
            new = [p for p in hits if p["pid"] not in seen]
            if new:
                # document-aware rerun: the new page plus its OM's unseen sibling pages (image cap C.VRAG_MAX_IMAGES);
                # a later <bbox> crop still applies to the retrieved page
                user_content = []
                for j, p in enumerate(sp for sp in sibling_pages(new[0]) if sp["pid"] not in seen):
                    if j > 0 and nimg >= vrag_max_images(q):
                        break
                    seen.append(p["pid"])
                    pids.append(p["pid"])
                    shown.append(p)
                    raw = Image.open(C.WORK / p["png"])
                    img, b64 = process_image(raw)
                    if j == 0:
                        crop_raw, crop_in = raw, img
                    raws.append(raw)
                    inputs.append(img)
                    nimg += 1
                    user_content += [{"type": "text", "text": f"Doc {len(shown)} (OM page {p['page']} of {len(om_pages()[p['om']])}):"},
                                     {"type": "image_url", "image_url": {"url": b64}}]
                raws.append(crop_raw)    # keep the retrieved page last for cropping (bookkeeping only, not shown)
                inputs.append(crop_in)
            else:
                user_content = [{"type": "text", "text": "No new documents were found for this query."}]
        elif action == "bbox" and raws:
            try:
                b = json.loads(arg)
                iw, ih = inputs[-1].size
                rw, rh = raws[-1].size
                box = [b[0] * rw / iw, b[1] * rh / ih, b[2] * rw / iw, b[3] * rh / ih]
                pad = 56
                box = [max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, rw), min(box[3] + pad, rh)]
                crop = raws[-1].crop(box)
                img, b64 = process_image(crop)
                nimg += 1
                raws.append(crop)
                inputs.append(img)
                user_content = [{"type": "image_url", "image_url": {"url": b64}}]
            except Exception:
                user_content = None
        if user_content is None:
            user_content = [{"type": "text", "text": VRAG_INVALID}]
        steps -= 1
        if steps == 0:
            user_content.append({"type": "text", "text": "please answer the question now with answer in <answer> ... </answer>"})
        messages.append({"role": "user", "content": user_content})


async def main_async(a):
    qs = load_questions(a.batch)
    tag = model_tag(a.model)
    out = C.ANSWER_DIR / f"{a.system}_{'text' if a.system == 'search_r1' else 'vision'}_{tag}.jsonl"
    done = done_ids(out)
    qs = [q for q in qs if q["qid"] not in done][: a.limit or None]
    print(f"{a.system}/{tag}: {len(qs)} questions -> {out}", flush=True)
    ctx = {"client": make_client(a.base_url), "model": a.model, "engine": DateFilteredColQwen(a.device)}
    ctx["ocr"] = load_ocr()  # Search-R1 reads it; for VRAG it is only used to check evidence quotes
    if a.system == "search_r1":
        from transformers import AutoTokenizer
        ctx["tok"] = AutoTokenizer.from_pretrained(a.model)
    fn = run_search_r1 if a.system == "search_r1" else run_vrag

    async def work(q):
        t0 = time.time()
        raw, pids, trace, n, shown = await fn(q, ctx)
        ans, ev = parse_evidence_lines(raw)
        rec = {"qid": q["qid"], "batch": q["batch"], "system": a.system,
               "modality": "text" if a.system == "search_r1" else "vision", "model": a.model,
               "answer": ans, "evidence": attach_evidence(ev, shown, ctx["ocr"]), "raw": raw,
               "pids": pids, "trace": trace, "steps": n, "seconds": round(time.time() - t0, 2)}
        append_jsonl(out, rec)
        return rec

    res = await run_pool(qs, work, a.concurrency)
    errs = [(q["qid"], e) for q, e in zip(qs, res) if isinstance(e, Exception)]
    for qid, e in errs[:5]:
        print("error", qid, repr(e)[:300])
    print(f"done: {len(qs) - len(errs)} answered, {len(errs)} errors (rerun to retry)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["search_r1", "vrag"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", default="all")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
