"""HippoRAG 2 (Gutierrez et al., ICML 2025), re-implemented from the official code
(OSU-NLP-Group/HippoRAG @ d5c8329, src/hipporag/HippoRAG.py) because the released package pins
torch 2.5 / vLLM 0.6.6 / transformers 4.45, which cannot serve Qwen3.5.

Faithful parts (same algorithm and defaults as the official code):
  OpenIE = NER prompt, then NER-conditioned triple prompt (verbatim prompts, vendor_hipporag2/);
  text_processing of triples; entity nodes = subjects/objects; fact edges (count-weighted),
  passage-entity edges (weight 1), synonymy edges (cosine >= 0.8, <=100 neighbours, entities with >2 alnum chars);
  query->fact scores (min-max normalised), top-5 facts, recognition-memory filter (verbatim DSPy prompt);
  phrase weights = fact score / #passages containing the phrase, averaged; passage seeds = normalised dense
  passage score x 0.05; undirected Personalized PageRank, damping 0.5; fallback to dense ranking when the
  filter keeps no fact.
Adaptations (disclosed in the paper):
  * a "passage" is one OM page, so the graph ranks pages;
  * the dense passage score is ColQwen2.5's page score (the same visual retriever every system uses);
    entities and facts are embedded with BGE-M3 (NV-Embed-v2 in the paper);
  * date filter: per question, the graph is restricted to pages eligible on date_asked, to the entities
    those pages mention, and to facts extracted from them, so nothing issued later can influence ranking.
"""
import ast
import difflib
import json
import pickle
import re
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

import config as C

sys.path.insert(0, str(Path(__file__).parent / "vendor_hipporag2"))
import openie_prompts as P  # noqa: E402
from filter_default_prompt import best_dspy_prompt  # noqa: E402


# ------------------------------------------------------------------ text helpers (official utils)
def text_processing(text):
    if isinstance(text, list):
        return [text_processing(t) for t in text]
    text = str(text)
    norm = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.casefold())
    return " ".join(norm.split())


def min_max_normalize(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    r = x.max() - x.min()
    return np.ones_like(x) if r == 0 else (x - x.min()) / r


# ---- OpenIE output parsing: ported from the official code (OSU-NLP-Group/HippoRAG @ d5c8329,
# information_extraction/openie_openai.py and utils/llm_utils.py). Replaces an earlier simplified parser that read
# a bare-list NER answer as empty and could not repair a triple list cut off at max_tokens.
def _extract_json_list_field(response, field_name):
    decoder = json.JSONDecoder()
    for start_index, character in enumerate(response):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(response[start_index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or field_name not in payload:
            continue
        value = payload[field_name]
        if not isinstance(value, list):
            raise ValueError(f"OpenIE response field {field_name!r} must be a list.")
        return value
    raise ValueError(f"OpenIE response does not contain a valid JSON object with {field_name!r}.")


def _parse_bare_json_string_list(response):
    """Return the response as a list of strings if it is exactly one JSON array of strings, else None."""
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        return None
    return payload


def _extract_ner_from_response(real_response):
    # The one-shot example is an object so the prompt also works with OpenAI JSON mode, but the
    # system prompt asks for "a JSON list", which newer open models follow literally.
    try:
        return _extract_json_list_field(real_response, "named_entities")
    except ValueError as object_error:
        entities = _parse_bare_json_string_list(real_response)
        if entities is None:
            raise ValueError(
                f"{object_error} Expected {{\"named_entities\": [...]}} or a bare JSON list of entity strings."
            ) from None
        return entities


def fix_broken_generated_json(json_str):
    """Official llm_utils.fix_broken_generated_json: cut after the last comma, then close unclosed braces and
    brackets (ignoring those inside string literals). Valid JSON is returned unchanged."""
    def find_unclosed(json_str):
        unclosed = []
        inside_string = False
        escape_next = False
        for char in json_str:
            if inside_string:
                if escape_next:
                    escape_next = False
                elif char == '\\':
                    escape_next = True
                elif char == '"':
                    inside_string = False
            else:
                if char == '"':
                    inside_string = True
                elif char in '{[':
                    unclosed.append(char)
                elif char in '}]':
                    if unclosed and ((char == '}' and unclosed[-1] == '{') or (char == ']' and unclosed[-1] == '[')):
                        unclosed.pop()
        return unclosed

    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError:
        pass
    last_comma_index = json_str.rfind(',')
    if last_comma_index != -1:
        json_str = json_str[:last_comma_index]
    unclosed_elements = find_unclosed(json_str)
    closing_map = {'{': '}', '[': ']'}
    for open_char in reversed(unclosed_elements):
        json_str += closing_map[open_char]
    return json_str


def filter_invalid_triples(triples):
    seen, out = set(), []
    for t in triples:
        if isinstance(t, (list, tuple)) and len(t) == 3:
            t = [str(x) for x in t]
            k = tuple(t)
            if k not in seen:
                seen.add(k)
                out.append(t)
    return out


# ------------------------------------------------------------------ OpenIE (LLM)
def ner_messages(passage):
    # ner.py prompt_template: system, one-shot user/assistant, then the passage
    return [
        {"role": "system", "content": P.ner_system},
        {"role": "user", "content": P.one_shot_ner_paragraph},
        {"role": "assistant", "content": P.one_shot_ner_output},
        {"role": "user", "content": passage},
    ]


def triple_messages(passage, entities):
    return [
        {"role": "system", "content": P.ner_conditioned_re_system},
        {"role": "user", "content": P.ner_conditioned_re_input},
        {"role": "assistant", "content": P.ner_conditioned_re_output},
        {"role": "user", "content": P.ner_conditioned_re_frame.format(
            passage=passage, named_entity_json=json.dumps({"named_entities": entities}))},
    ]


NER_MAX_TOKENS, TRIPLE_MAX_TOKENS = 2048, 4096   # official OpenIE defaults (openie_openai.OpenIE.__init__)


async def openie_page(client, model, chat, pid, passage):
    """Official OpenIE flow: NER, then NER-conditioned triple extraction; a response cut off at max_tokens is
    repaired with fix_broken_generated_json; a response that still cannot be parsed yields an empty list and
    an error note (the official code logs it and returns empty output)."""
    errors = []
    ner_raw, ner_meta = await chat(client, model, ner_messages(passage), max_tokens=NER_MAX_TOKENS)
    try:
        real = fix_broken_generated_json(ner_raw) if ner_meta.get("finish_reason") == "length" else ner_raw
        ents = list(dict.fromkeys(str(e) for e in _extract_ner_from_response(real)))
    except Exception as e:
        ents, _ = [], errors.append(f"ner: {e}")
    tri_raw, tri_meta = await chat(client, model, triple_messages(passage, ents), max_tokens=TRIPLE_MAX_TOKENS)
    try:
        real = fix_broken_generated_json(tri_raw) if tri_meta.get("finish_reason") == "length" else tri_raw
        triples = filter_invalid_triples(_extract_json_list_field(real, "triples"))
    except Exception as e:
        triples, _ = [], errors.append(f"triples: {e}")
    return {"pid": pid, "entities": ents, "triples": triples,
            "finish": [ner_meta.get("finish_reason"), tri_meta.get("finish_reason")], "errors": errors,
            "raw": {"ner": ner_raw, "triples": tri_raw}}


# ------------------------------------------------------------------ graph construction
def build_graph(openie_rows, pages, embed_fn):
    """openie_rows: {pid: {"triples": [...]}}; embed_fn(list[str]) -> L2-normalised np.ndarray."""
    import igraph as ig
    pids = [p["pid"] for p in pages]
    chunk_triples = [[text_processing(t) for t in openie_rows.get(pid, {}).get("triples", [])] for pid in pids]
    chunk_entities = []
    for triples in chunk_triples:
        ents = set()
        for t in triples:
            if len(t) == 3:
                ents.update([t[0], t[2]])
        chunk_entities.append(sorted(ents))
    entities = sorted({e for es in chunk_entities for e in es})
    facts = sorted({tuple(t) for ts in chunk_triples for t in ts if len(t) == 3})

    ent_idx = {e: i for i, e in enumerate(entities)}
    n_ent, n_pg = len(entities), len(pids)
    page_node = {pid: n_ent + i for i, pid in enumerate(pids)}  # vertex ids: entities first, then pages

    edges = {}
    ent_pages = [set() for _ in entities]
    fact_pages = {f: set() for f in facts}
    for pid, triples, ents in zip(pids, chunk_triples, chunk_entities):
        for t in triples:
            if len(t) != 3:
                continue
            a, b = sorted((ent_idx[t[0]], ent_idx[t[2]]))
            edges[(a, b)] = edges.get((a, b), 0.0) + 1.0         # fact edge, counted
            fact_pages[tuple(t)].add(pid)
        for e in ents:
            edges[(ent_idx[e], page_node[pid])] = 1.0             # passage edge
            ent_pages[ent_idx[e]].add(pid)

    ent_emb = embed_fn(entities) if entities else np.zeros((0, 1024))
    n_syn = 0
    if len(entities):
        sims = ent_emb @ ent_emb.T
        for i, e in enumerate(entities):
            if len(re.sub("[^A-Za-z0-9]", "", e)) <= 2:
                continue
            order = np.argsort(-sims[i])[: C.HIPPO_SYNONYM_TOPK]
            k = 0
            for j in order:
                if sims[i, j] < C.HIPPO_SYNONYM_THRESHOLD or k >= C.HIPPO_SYNONYM_MAX_NN:
                    break
                if j != i and entities[j]:
                    a, b = sorted((i, int(j)))
                    edges[(a, b)] = max(edges.get((a, b), 0.0), float(sims[i, j]))
                    n_syn += 1
                    k += 1

    fact_emb = embed_fn([str(f) for f in facts]) if facts else np.zeros((0, 1024))
    g = ig.Graph(n=n_ent + n_pg, edges=list(edges.keys()), directed=False)
    g.es["weight"] = list(edges.values())
    state = dict(pids=pids, entities=entities, facts=facts, fact_pages={str(k): sorted(v) for k, v in fact_pages.items()},
                 ent_pages=[sorted(s) for s in ent_pages], n_ent=n_ent, n_syn=n_syn)
    return g, state, ent_emb, fact_emb


def save_graph(g, state, ent_emb, fact_emb, d=C.GRAPH_DIR):
    d.mkdir(parents=True, exist_ok=True)
    g.write_pickle(str(d / "graph.pkl"))
    pickle.dump(state, open(d / "state.pkl", "wb"))
    np.save(d / "entity_emb.npy", ent_emb)
    np.save(d / "fact_emb.npy", fact_emb)


def load_graph(d=C.GRAPH_DIR):
    import igraph as ig
    return (ig.Graph.Read_Pickle(str(d / "graph.pkl")), pickle.load(open(d / "state.pkl", "rb")),
            np.load(d / "entity_emb.npy"), np.load(d / "fact_emb.npy"))


# ------------------------------------------------------------------ recognition memory (fact filter)
_ONE_IN = ("[[ ## question ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\n"
           "Respond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` "
           "(must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`.")
_ONE_OUT = "[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n[[ ## completed ## ]]"


def filter_messages(question, candidate_facts):
    prog = best_dspy_prompt["prog"]
    msgs = [{"role": "system", "content": prog["system"]}]
    for d in prog["demos"]:
        msgs.append({"role": "user", "content": _ONE_IN.format(question=d["question"], fact_before_filter=d["fact_before_filter"])})
        msgs.append({"role": "assistant", "content": _ONE_OUT.format(fact_after_filter=d["fact_after_filter"])})
    msgs.append({"role": "user", "content": _ONE_IN.format(
        question=question, fact_before_filter=json.dumps({"fact": [list(f) for f in candidate_facts]}))})
    return msgs


def parse_filter(resp, candidates):
    m = re.search(r"\[\[ ## fact_after_filter ## \]\](.*?)(\[\[ ## completed ## \]\]|$)", resp, re.S)
    body = (m.group(1) if m else resp).strip()
    facts = []
    for loader in (json.loads, ast.literal_eval):
        try:
            v = loader(body)
            facts = v.get("fact", []) if isinstance(v, dict) else []
            break
        except Exception:
            continue
    out = []
    cand_str = [str(list(c)) for c in candidates]
    for f in facts:  # official code maps each generated fact to its closest candidate with difflib
        best = difflib.get_close_matches(str(list(f)), cand_str, n=1, cutoff=0.0)
        if best:
            i = cand_str.index(best[0])
            if i not in out:
                out.append(i)
    return out


# ------------------------------------------------------------------ retrieval
class HippoRAG2:
    def __init__(self, embed_query_fn):
        self.g, self.s, self.ent_emb, self.fact_emb = load_graph()
        self.embed_query = embed_query_fn
        self.pid_index = {p: i for i, p in enumerate(self.s["pids"])}
        self.fact_page_sets = [set(self.s["fact_pages"][str(f)]) for f in self.s["facts"]]
        self.ent_index = {e: i for i, e in enumerate(self.s["entities"])}

    def candidate_facts(self, question, eligible_pids):
        """Top-k facts among facts extracted from eligible pages (official: min-max normalised dot product)."""
        ok = np.array([bool(ps & eligible_pids) for ps in self.fact_page_sets])
        if not ok.any():
            return [], np.array([])
        q = self.embed_query([question])[0]
        raw = self.fact_emb @ q
        scores = np.full(len(raw), -np.inf)
        scores[ok] = min_max_normalize(raw[ok])
        top = [int(i) for i in np.argsort(-scores)[: C.HIPPO_LINKING_TOP_K] if ok[i]]
        return top, scores

    async def retrieve(self, question, eligible_pids, colqwen_scores, client, model, chat):
        """colqwen_scores: np.array over all pages (aligned with state['pids']).
        Returns ranked eligible pids and a log."""
        n_ent = self.s["n_ent"]
        elig_idx = [self.pid_index[p] for p in self.s["pids"] if p in eligible_pids]
        dense = np.array([colqwen_scores[i] for i in elig_idx])
        dense_n = min_max_normalize(dense)
        dense_rank = [self.s["pids"][elig_idx[i]] for i in np.argsort(-dense_n)]

        top, fscores = self.candidate_facts(question, eligible_pids)
        log = {"facts_before": [list(self.s["facts"][i]) for i in top]}
        kept = []
        if top:
            resp, _ = await chat(client, model, filter_messages(question, [self.s["facts"][i] for i in top]), max_tokens=512)
            kept = [top[i] for i in parse_filter(resp, [self.s["facts"][i] for i in top])][: C.HIPPO_LINKING_TOP_K]
        log["facts_after"] = [list(self.s["facts"][i]) for i in kept]
        if not kept:  # official fallback: dense passage ranking
            log["fallback"] = "dense"
            return dense_rank[: C.RANK_DEPTH], log

        # sub-graph of eligible pages + entities they mention (no information from later OMs)
        ok_ents = [i for i, ps in enumerate(self.s["ent_pages"]) if set(ps) & eligible_pids]
        keep_vertices = ok_ents + [n_ent + i for i in elig_idx]
        sub = self.g.induced_subgraph(keep_vertices)
        vmap = {v: k for k, v in enumerate(keep_vertices)}

        phrase_w = np.zeros(len(keep_vertices))
        occurs = np.zeros(len(keep_vertices))
        for fi in kept:
            subj, _, obj = self.s["facts"][fi]
            for ph in (subj, obj):
                ei = self.ent_index.get(ph)
                if ei is None or ei not in vmap:
                    continue
                n_src = len(set(self.s["ent_pages"][ei]) & eligible_pids) or 1
                phrase_w[vmap[ei]] += fscores[fi] / n_src
                occurs[vmap[ei]] += 1
        phrase_w = np.divide(phrase_w, occurs, out=np.zeros_like(phrase_w), where=occurs != 0)
        # official get_top_k_weights: keep only the link_top_k strongest phrases
        nz = np.argsort(-phrase_w)[: C.HIPPO_LINKING_TOP_K]
        mask = np.zeros_like(phrase_w, dtype=bool)
        mask[nz] = True
        phrase_w = np.where(mask, phrase_w, 0.0)

        passage_w = np.zeros(len(keep_vertices))
        for k, gi in enumerate(elig_idx):
            passage_w[vmap[n_ent + gi]] = dense_n[k] * C.HIPPO_PASSAGE_NODE_WEIGHT
        reset = phrase_w + passage_w
        reset = np.where(np.isnan(reset) | (reset < 0), 0, reset)
        if reset.sum() <= 0:
            log["fallback"] = "no_seed"
            return dense_rank[: C.RANK_DEPTH], log
        pr = sub.personalized_pagerank(vertices=range(sub.vcount()), damping=C.HIPPO_DAMPING, directed=False,
                                       weights="weight", reset=reset.tolist(), implementation="prpack")
        page_scores = [(self.s["pids"][gi], pr[vmap[n_ent + gi]]) for gi in elig_idx]
        page_scores.sort(key=lambda x: -x[1])
        return [p for p, _ in page_scores][: C.RANK_DEPTH], log
