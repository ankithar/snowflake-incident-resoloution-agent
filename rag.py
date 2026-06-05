"""
RAG pipeline: crawl Snowflake community and docs, chunk text, build FAISS (dense), BM25 (sparse), Cross-Encoder reranker,
combine using Reciprocal Rank Fusion (RRF), and query with OpenAI LLM.

Requirements (pip install):
  - requests beautifulsoup4 tqdm numpy faiss-cpu sentence-transformers rank_bm25 langchain openai

Set OPENAI_API_KEY in env to use the LLM.
"""

import os
import re
import time
import math
import json
import requests
from urllib.parse import urljoin, urlparse
from collections import deque, defaultdict

from bs4 import BeautifulSoup
from tqdm.auto import tqdm

import numpy as np

from sentence_transformers import SentenceTransformer, util
from sentence_transformers import CrossEncoder

# # Import sentence-transformers and cross-encoder
# try:
#     from sentence_transformers import SentenceTransformer, util
#     from sentence_transformers import CrossEncoder
# except Exception:
#     SentenceTransformer = None
#     CrossEncoder = None

# BM25
try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

# FAISS
try:
    import faiss
except Exception:
    faiss = None

# LangChain text splitter
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except Exception:
    RecursiveCharacterTextSplitter = None

# OpenAI
try:
    import openai
except Exception:
    openai = None

from dotenv import load_dotenv
load_dotenv()


def fetch_page_text(url, timeout=10):
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "rag-scraper/1.0"})
        if r.status_code != 200:
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        # remove scripts/styles
        for s in soup(["script", "style", "noscript", "iframe"]):
            s.decompose()
        # get main text
        texts = soup.stripped_strings
        return "\n".join(texts)
    except Exception:
        return ""


def crawl_site(start_url, max_pages=200, allowed_netlocs=None):
    parsed = urlparse(start_url)
    base_netloc = parsed.netloc
    if allowed_netlocs is None:
        allowed_netlocs = {base_netloc}

    seen = set()
    q = deque([start_url])
    pages = []

    while q and len(pages) < max_pages:
        url = q.popleft()
        if url in seen:
            continue
        seen.add(url)
        try:
            r = requests.get(url, timeout=10, headers={"User-Agent": "rag-scraper/1.0"})
        except Exception:
            continue
        if r.status_code != 200 or 'text/html' not in r.headers.get('Content-Type',''):
            continue
        soup = BeautifulSoup(r.text, 'html.parser')
        # collect visible text
        for s in soup(["script", "style", "noscript", "iframe"]):
            s.decompose()
        texts = list(soup.stripped_strings)
        text = "\n".join(texts)
        pages.append({'url': url, 'text': text})
        # enqueue internal links
        for a in soup.find_all('a', href=True):
            href = a['href']
            abs_url = urljoin(url, href)
            p = urlparse(abs_url)
            if p.scheme not in ('http','https'):
                continue
            if p.netloc not in allowed_netlocs:
                continue
            # skip mailto, anchors
            if p.fragment:
                abs_url = abs_url.split('#')[0]
            if abs_url in seen:
                continue
            q.append(abs_url)
    return pages


def chunk_texts(pages, chunk_size=1000, chunk_overlap=200):
    texts = []
    ids = []
    metadatas = []

    if RecursiveCharacterTextSplitter is None:
        # naive splitter
        for p in pages:
            content = p['text']
            start = 0
            i = 0
            while start < len(content):
                chunk = content[start:start+chunk_size]
                texts.append(chunk)
                ids.append(p['url'] + f"#chunk-{i}")
                metadatas.append({'source': p['url']})
                i += 1
                start += chunk_size - chunk_overlap
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for p in pages:
            chunks = splitter.split_text(p['text'])
            for i,ch in enumerate(chunks):
                texts.append(ch)
                ids.append(p['url'] + f"#chunk-{i}")
                metadatas.append({'source': p['url']})

    return texts, ids, metadatas


class RAGIndex:
    def __init__(self, embed_model_name='all-MiniLM-L6-v2', cross_encoder_model='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        if SentenceTransformer is None:
            raise RuntimeError('sentence-transformers not installed')
        self.embedder = SentenceTransformer(embed_model_name)
        self.cross_encoder = CrossEncoder(cross_encoder_model) if CrossEncoder is not None else None
        self.faiss_index = None
        self.faiss_id_map = []
        self.bm25 = None
        self.texts = []
        self.ids = []
        self.metadatas = []
        self.embeddings = None

    def build(self, texts, ids, metadatas, faiss_dim=None):
        self.texts = texts
        self.ids = ids
        self.metadatas = metadatas
        # embeddings
        print('Computing embeddings...')
        embs = self.embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        self.embeddings = embs.astype('float32')

        # FAISS
        if faiss is None:
            raise RuntimeError('faiss not installed')
        d = self.embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        # normalize for cosine similarity
        faiss.normalize_L2(self.embeddings)
        index.add(self.embeddings)
        self.faiss_index = index
        self.faiss_id_map = ids

        # BM25
        if BM25Okapi is None:
            raise RuntimeError('rank_bm25 not installed')
        tokenized = [simple_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def search_faiss(self, query, top_k=50):
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        q_emb = q_emb.astype('float32')
        faiss.normalize_L2(q_emb)
        D, I = self.faiss_index.search(q_emb, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            results.append({'id': self.ids[idx], 'text': self.texts[idx], 'score': float(score)})
        return results

    def search_bm25(self, query, top_k=100):
        tokens = simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        topn = np.argsort(scores)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(topn):
            results.append({'id': self.ids[idx], 'text': self.texts[idx], 'score': float(scores[idx]), 'rank': rank+1})
        return results

    def cross_rerank(self, query, candidates, top_k=10):
        if self.cross_encoder is None:
            return candidates[:top_k]
        pairs = [(query, c['text']) for c in candidates]
        try:
            # Prefer passing tuple pairs (query, text) — newer/expected API
            scores = self.cross_encoder.predict(pairs)
        except TypeError:
            # Some transformers/tokenizer versions cause a TypeError during tokenization.
            # Try the older concatenated-string form as a fallback.
            try:
                scores = self.cross_encoder.predict([q + ' </s> ' + t for q, t in pairs])
            except Exception as e2:
                print('CrossEncoder predict failed, skipping rerank:', e2)
                return candidates[:top_k]
        except Exception as e:
            print('CrossEncoder predict failed, skipping rerank:', e)
            return candidates[:top_k]
        # attach cross scores and return top_k
        for c, s in zip(candidates, scores):
            c['cross_score'] = float(s)
        candidates = sorted(candidates, key=lambda x: x['cross_score'], reverse=True)
        return candidates[:top_k]


def simple_tokenize(text):
    text = text.lower()
    tokens = re.findall(r"\w+", text)
    return tokens


def reciprocal_rank_fusion(ranked_lists, k=60, top_n=100):
    # ranked_lists: list of lists of ids in rank order
    score_map = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            score_map[doc] += 1.0 / (k + rank)
    # return ids sorted by score
    items = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc,score in items][:top_n]


def assemble_context(docs, max_chars=3500):
    out = []
    cur = 0
    for d in docs:
        piece = f"Source: {d.get('id')}\n{d.get('text')}\n---\n"
        if cur + len(piece) > max_chars:
            break
        out.append(piece)
        cur += len(piece)
    return "\n".join(out)


def ask_openai(question, context, max_tokens=500, model='gpt-4o-mini'):
    if openai is None:
        raise RuntimeError('openai library not installed')
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('Set OPENAI_API_KEY in environment')

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    prompt = (
        "You are a Snowflake expert. Use the provided context excerpts from Snowflake docs and community to answer the user question. "
        "If the answer is not present, say so and provide reasonable troubleshooting steps.\n\nContext:\n" + context + "\nUser question: " + question
    )

    # Try Chat Completions first (openai-python >=1.0.0)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant with Snowflake expertise."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.0
        )
        # robust extraction: try attribute access, then dict access
        try:
            return resp.choices[0].message.content.strip()
        except Exception:
            try:
                return resp['choices'][0]['message']['content'].strip()
            except Exception:
                return str(resp)
    except Exception as e:
        # fallback to Responses API (if available) and provide clear errors
        print("Chat completion failed, falling back to Responses API:", e)
        try:
            resp = client.responses.create(model=model, input=prompt, max_tokens=max_tokens)
            # try common attribute-based extraction
            try:
                if hasattr(resp, "output") and resp.output and hasattr(resp.output[0], "content"):
                    c0 = resp.output[0].content[0]
                    if hasattr(c0, "text"):
                        return c0.text.strip()
                    if isinstance(c0, dict) and "text" in c0:
                        return c0["text"].strip()
                # dict-style fallback
                if isinstance(resp, dict):
                    out = resp.get("output", [])
                    if out and isinstance(out[0], dict):
                        content = out[0].get("content", [])
                        if content and isinstance(content[0], dict) and "text" in content[0]:
                            return content[0]["text"].strip()
            except Exception:
                pass
            return str(resp)
        except Exception as e2:
            raise RuntimeError(f'OpenAI request failed: {e2}')


def demo_run(query):
    # Crawl a small number of pages from the two domains
    print('Crawling community.snowflake.com (limited)...')
    community_pages = crawl_site('https://community.snowflake.com', max_pages=60, allowed_netlocs={"community.snowflake.com"})
    print(f'Got {len(community_pages)} pages from community')
    print('Crawling docs.snowflake.com (limited)...')
    docs_pages = crawl_site('https://docs.snowflake.com', max_pages=80, allowed_netlocs={"docs.snowflake.com"})
    print(f'Got {len(docs_pages)} pages from docs')

    pages = community_pages + docs_pages
    texts, ids, metas = chunk_texts(pages, chunk_size=800, chunk_overlap=100)
    print(f'Generated {len(texts)} chunks')

    rag = RAGIndex()
    rag.build(texts, ids, metas)

    print('\nQuery: ', query)

    faiss_res = rag.search_faiss(query, top_k=100)
    faiss_ids = [r['id'] for r in faiss_res]
    bm25_res = rag.search_bm25(query, top_k=200)
    bm25_ids = [r['id'] for r in bm25_res]

    # RRF fusion
    fused = reciprocal_rank_fusion([faiss_ids, bm25_ids], k=60, top_n=200)

    # collect candidate docs (preserve text)
    id_to_doc = {d['id']: d for d in faiss_res}
    for r in bm25_res:
        if r['id'] not in id_to_doc:
            id_to_doc[r['id']] = {'id': r['id'], 'text': r['text']}

    candidates = [id_to_doc[i] for i in fused if i in id_to_doc]

    # cross-encoder rerank top 30
    reranked = rag.cross_rerank(query, candidates[:100], top_k=10)

    context = assemble_context(reranked, max_chars=3500)

    print('\nRetrieval snippets:')
    for r in reranked[:5]:
        print('-', r['id'])

    ans = ask_openai(query, context)
    return ans


if __name__ == '__main__':
    query = "snowflake.connector.errors.ProgrammingError: 100050 (22000): String Ankitha Radhakrishna Compliance Verification Audit - Notes: User registration requested from unverified IP address, pending manual override by senior compliance manager...' is too long and would be truncated [2026-06-04, 14:32:14 UTC] {taskinstance.py:2698} ERROR - Task failed with exception"
    resolution = demo_run(query)
    print('\n=== Answer ===\n')
    print(resolution)
