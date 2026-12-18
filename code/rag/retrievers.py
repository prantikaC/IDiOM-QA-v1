"""Retrievers shared by all systems.

- ColQwen2.5 (vidore/colqwen2.5-v0.2): multi-vector page-image retrieval (ColPali family; M3DocRAG uses this family).
- BGE-M3 dense over the page OCR text (the text retriever in ViDoRAG's hybrid search; also a retrieval-only row).
- BM25 over the page OCR text (retrieval-only row).
All retrievers rank PAGES, and every ranking is restricted to pages eligible under the date filter.
"""
import re

import numpy as np
import torch

import config as C


class ColQwen:
    def __init__(self, device="cuda"):
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
        self.device = device
        # load on CPU, then move: with device_map, transformers 5 pre-allocates a second model-sized block on the GPU,
        # which does not fit next to a vLLM server on a 48 GB card (weights and outputs are identical either way)
        self.model = ColQwen2_5.from_pretrained(C.COLQWEN_MODEL, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc = ColQwen2_5_Processor.from_pretrained(C.COLQWEN_MODEL)
        self.page_embs = None

    @torch.no_grad()
    def embed_images(self, images, bs=4):
        out = []
        for i in range(0, len(images), bs):
            b = self.proc.process_images(images[i:i + bs]).to(self.device)
            out.extend([e.to("cpu", torch.float16) for e in self.model(**b)])
        return out

    @torch.no_grad()
    def embed_queries(self, queries, bs=16):
        out = []
        for i in range(0, len(queries), bs):
            b = self.proc.process_queries(queries[i:i + bs]).to(self.device)
            out.extend([e.to("cpu", torch.float16) for e in self.model(**b)])
        return out

    def load_index(self):
        self.page_embs = torch.load(C.COLQWEN_EMB)
        return self

    def scores(self, queries):
        """Late-interaction (MaxSim) scores, shape (n_queries, n_pages)."""
        q = self.embed_queries(queries)
        return self.proc.score_multi_vector(q, self.page_embs, batch_size=64).float().numpy()


class BGEM3:
    """BGE-M3 dense embeddings (CLS pooling, L2-normalised), as in the model card's dense mode."""
    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(C.BGE_MODEL)
        self.model = AutoModel.from_pretrained(C.BGE_MODEL, torch_dtype=torch.float16).to(device).eval()

    @torch.no_grad()
    def embed(self, texts, bs=16, max_len=8192):
        out = []
        for i in range(0, len(texts), bs):
            t = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
            h = self.model(**t).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024), np.float32)


_tok = re.compile(r"[a-z0-9]+")


def bm25_tokens(text):
    return _tok.findall(text.lower())


class BM25:
    def __init__(self, texts):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([bm25_tokens(t) or ["_"] for t in texts])

    def scores(self, query):
        return np.asarray(self.bm.get_scores(bm25_tokens(query)), dtype=np.float32)


def rank_eligible(scores, mask, depth=C.RANK_DEPTH):
    """Indices of the best `depth` eligible pages, best first."""
    s = np.where(mask, scores, -np.inf)
    idx = np.argsort(-s)
    idx = [i for i in idx if mask[i]]
    return idx[:depth]


def gmm_select(ranked, scores, input_length, max_valid, min_valid):
    """ViDoRAG's dynamic top-k (Alibaba-NLP/ViDoRAG @ 2c1ec39, search_engine.py::gmm):
    fit a 2-component GMM on the top `input_length` scores, keep the high-score cluster,
    capped at max_valid and padded from the other cluster up to min_valid."""
    from sklearn.mixture import GaussianMixture
    cand = ranked[:input_length]
    if len(cand) < 2:
        return list(cand)
    sc = np.array([scores[i] for i in cand]).reshape(-1, 1)
    labels = GaussianMixture(n_components=2, n_init=1, random_state=0).fit(sc).predict(sc)
    groups = [[c for c, l in zip(cand, labels) if l == lab] for lab in np.unique(labels)]
    gmax = [max(scores[i] for i in g) for g in groups]
    order = np.argsort(-np.array(gmax))
    if len(order) == 1:
        return groups[0][:max_valid]
    keep = list(groups[order[0]])
    if len(keep) > max_valid:
        keep = keep[:max_valid]
    elif len(keep) < min_valid:
        keep += groups[order[1]][:min_valid - len(keep)]
    return keep


def vidorag_hybrid(vl_ranked, vl_scores, tx_ranked, tx_scores, topk=C.TOP_K):
    """ViDoRAG dynamic hybrid retrieval (HybridSearchEngine.search, union_result=False branch):
    GMM-select from the visual and the text ranking, take their union, then fill up to the next
    candidate length with pages found by both retrievers, then with further visual pages."""
    vl = gmm_select(vl_ranked, vl_scores, topk * 2, topk, 5)
    tx = gmm_select(tx_ranked, tx_scores, topk * 2, topk, 5)
    chosen = []
    for i in vl + tx:
        if i not in chosen:
            chosen.append(i)
    overlap = [i for i in vl_ranked if i in tx_ranked]
    cand_len = [1, 2, 4, 6, 9, 12, 16, 20]
    target = min(x for x in cand_len if x >= len(chosen)) if len(chosen) <= 20 else len(chosen)
    extra = [i for i in overlap if i not in chosen][: target - len(chosen)]
    extra += [i for i in vl_ranked if i not in extra and i not in chosen]
    chosen += extra[: target - len(chosen)]
    return chosen
