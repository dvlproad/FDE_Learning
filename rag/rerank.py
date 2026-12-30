#!/usr/bin/env python3
"""打分式 rerank：用 Ollama 生成模型给候选块打「能不能回答」的分并重排；解析失败回退原 RRF 顺序。"""
from __future__ import annotations
import re
import subprocess

RERANK_METHODS = ("none", "llm", "cross-encoder")
RERANK_MODEL = "qwen3.5:4b"
RERANK_THINK = "false"

def build_rerank_prompt(question: str, candidates: list[tuple[float, dict]]) -> str:
    blocks = "\n".join(
        f"[{i}] source: {d['source']} (chunk {d['chunk']})\n{d['text']}"
        for i, (_, d) in enumerate(candidates, 1)
    )
    return f"""你是检索相关性评分器。判断每个候选块能不能回答下面的问题，按 0~5 分打分（0=完全不能回答，5=直接给出答案）。
只输出「编号:分数」，每块一行，不要输出任何其他文字。

示例：
1:5
2:0
3:4

【候选块】
{blocks}

【问题】
{question}

【评分】"""

def parse_scores(text: str, n: int) -> dict[int, float]:
    scores = {}
    for line in text.splitlines():
        m = re.search(r"(?:^|[^\d])(\d+)\s*[:：]\s*(\d+(?:\.\d+)?)(?!\d)", line)
        if not m:
            continue
        idx, val = int(m.group(1)), float(m.group(2))
        if 1 <= idx <= n and 0.0 <= val <= 5.0 and idx not in scores:
            scores[idx] = val
    return scores

def rerank_candidates(question: str, candidates: list[tuple[float, dict]],
                      method: str = "none", model: str = RERANK_MODEL, think: str = RERANK_THINK):
    if method == "none":
        return candidates
    if method == "cross-encoder":
        raise NotImplementedError("cross-encoder 重排尚未实现，请先用 --rerank-method none 或 llm")
    if method != "llm":
        raise ValueError(f"unknown --rerank-method: {method}（可选 {' / '.join(RERANK_METHODS)}）")
    if len(candidates) < 2:
        return candidates
    prompt = build_rerank_prompt(question, candidates)
    p = subprocess.run(["ollama", "run", f"--think={think}", model],
                       input=prompt, text=True, capture_output=True)
    if p.returncode != 0:
        return candidates
    scores = parse_scores(p.stdout, len(candidates))
    if len(scores) < 2:
        return candidates
    n = len(candidates)
    reranked = []
    for i, (old_score, d) in enumerate(candidates, 1):
        val = scores.get(i)
        if val is None:
            val = 5.0 * (n - i) / n
        reranked.append((val, d))
    reranked.sort(key=lambda x: x[0], reverse=True)
    return reranked
