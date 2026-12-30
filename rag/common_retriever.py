#!/usr/bin/env python3
"""检索公共库：模式解析 parse_modes 与统一检索入口 search()（供 query.py 与 eval_retrieve.py 共用）。"""
from __future__ import annotations
import math, sys
from collections import Counter

from common import tokenize, embed
from rerank import rerank_candidates, RERANK_MODEL, RERANK_METHODS

def check_index_files(retrieve_mode, index, vectors):
    missing = []
    if "bm25" in retrieve_mode and not index:
        missing.append("--retrieve-base-index-file rag_data/hexo_architecture/base_index.json")
    if "vector" in retrieve_mode and not vectors:
        missing.append("--retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json")
    if missing:
        print(f"缺少必选参数 {' 和 '.join(missing)}：当前 --retrieve-mode={','.join(sorted(retrieve_mode))} 需按模式加载对应索引，请显式指定索引文件路径。", file=sys.stderr)
        sys.exit(2)
    if "bm25" not in retrieve_mode and index:
        print("[提示] --retrieve-base-index-file 仅在 --retrieve-mode 含 bm25 时加载，本次已忽略。", file=sys.stderr)
    if "vector" not in retrieve_mode and vectors:
        print("[提示] --retrieve-vector-index-file 仅在 --retrieve-mode 含 vector 时加载，本次已忽略。", file=sys.stderr)

def bm25_score(query_tokens, doc, df, N, avgdl, k1=1.5, b=0.75):
    score = 0.0
    tf = doc["tf"]
    dl = doc["len"] or 1
    qtf = Counter(query_tokens)
    for t, qn in qtf.items():
        if t not in tf:
            continue
        n = df.get(t, 0)
        idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
        f = tf[t]
        denom = f + k1 * (1 - b + b * dl / avgdl)
        score += idf * (f * (k1 + 1) / denom) * (1 + 0.2 * (qn - 1))
    # 标题命中轻微加权
    title_lower = doc.get("title", "").lower()
    for t in set(query_tokens):
        if len(t) >= 2 and t in title_lower:
            score += 0.5
    return score

def dedup_top(scored, top_k):
    seen = set()
    results = []
    for s, d in scored:
        key = (d["source"], d["chunk"])
        if key in seen:
            continue
        seen.add(key)
        results.append((s, d))
        if len(results) >= top_k:
            break
    return results

def bm25_ranking(index, q_tokens, top_k):
    docs = index["docs"]
    df = index["df"]
    N = len(docs)
    avgdl = index["meta"]["avgdl"] or 1
    scored = []
    for d in docs:
        s = bm25_score(q_tokens, d, df, N, avgdl)
        if s > 0:
            scored.append((s, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return dedup_top(scored, top_k)

def cosine(q: list[float], v: list[float]) -> float:
    dot = sum(a * b for a, b in zip(q, v))
    nq = math.sqrt(sum(a * a for a in q))
    nv = math.sqrt(sum(a * a for a in v))
    return dot / (nq * nv) if nq and nv else 0.0

def vector_ranking(vectors, q_vector, top_k):
    scored = [(cosine(q_vector, d["vector"]), d) for d in vectors["docs"]]
    scored.sort(key=lambda x: x[0], reverse=True)
    return dedup_top(scored, top_k)

def rrf_fuse(rankings, k=60, top_k=5):
    by_key = {}
    scores = {}
    for ranking in rankings:
        for rank, (_, d) in enumerate(ranking, 1):
            key = (d["source"], d["chunk"])
            by_key.setdefault(key, d)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    fused = [(scores[key], by_key[key]) for key in scores]
    fused.sort(key=lambda x: x[0], reverse=True)
    return fused[:top_k]

def parse_modes(mode: str) -> set[str]:
    parts = {p.strip() for p in mode.split(",") if p.strip()}
    if not parts or not parts <= {"bm25", "vector"}:
        raise ValueError(f"unknown --retrieve-mode: {mode}（可选 bm25 / vector / bm25,vector）")
    return parts

def check_rerank_method(method: str, model: str | None, votes: int | None = None):
    if method not in RERANK_METHODS:
        print(f"--rerank-method 取值 '{method}' 无效（可选 {' / '.join(RERANK_METHODS)}）。", file=sys.stderr)
        sys.exit(2)
    if method == "cross-encoder":
        print("cross-encoder 重排尚未实现，请先用 --rerank-method none 或 llm-yesno。", file=sys.stderr)
        sys.exit(2)
    if method == "llm-score":
        print("分数版（llm-score）实测较差、已改为能不能版，请用 --rerank-method llm-yesno（详见第六章实测对比）。", file=sys.stderr)
        sys.exit(2)
    if method == "llm-yesno" and votes is None:
        print("缺少必选参数 --rerank-votes：已选 --rerank-method llm-yesno，须显式写明判断轮数（1=单轮 / >1=多轮全不能才剔）。", file=sys.stderr)
        sys.exit(2)
    if method != "llm-yesno" and model:
        print("[提示] --rerank-model 仅在 --rerank-method llm-yesno 时生效，本次已忽略。", file=sys.stderr)
    if method != "llm-yesno" and votes is not None:
        print("[提示] --rerank-votes 仅在 --rerank-method llm-yesno 时生效，本次已忽略。", file=sys.stderr)

def search(index, question: str, top_k: int = 5, mode: str = "bm25,vector",
           vectors=None, rrf_k: int = 10, candidate_k: int = 50,
           rerank_method: str = "none", rerank_model: str | None = None,
           rerank_votes: int | None = None):
    channels = parse_modes(mode)
    q_tokens = tokenize(question)
    need_vector = "vector" in channels
    if need_vector and vectors is None:
        raise ValueError("含 vector 的检索方式需要 --retrieve-vector-index-file 指向 vector_index.json")
    q_vector = embed([question], vectors["model"])[0] if need_vector else None
    rerank_on = rerank_method != "none"
    pool_k = 15 if rerank_on and top_k < 15 else top_k
    limit = pool_k if len(channels) == 1 else candidate_k
    rankings = []
    if "bm25" in channels:
        rankings.append(bm25_ranking(index, q_tokens, limit))
    if "vector" in channels:
        rankings.append(vector_ranking(vectors, q_vector, limit))
    if len(rankings) == 1:
        candidates = rankings[0]
    else:
        candidates = rrf_fuse(rankings, k=rrf_k, top_k=pool_k)
    if rerank_on:
        candidates = rerank_candidates(question, candidates, method=rerank_method,
                                       model=rerank_model or RERANK_MODEL, votes=rerank_votes or 1)
        return dedup_top(candidates, top_k), q_tokens
    return candidates, q_tokens
