#!/usr/bin/env python3
"""判断式 rerank：用 Ollama 生成模型逐块判断「能不能回答」，只把判「不能」的块往后移；解析失败回退原 RRF 顺序。"""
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
    return f"""你是检索相关性判断器。判断每个候选块能不能回答下面的问题，只回答「能」或「不能」。
只输出「编号:能」或「编号:不能」，每块一行，不要输出任何其他文字。

示例：
1:能
2:不能
3:能

【候选块】
{blocks}

【问题】
{question}

【判断】"""

def parse_scores(text: str, n: int) -> dict[int, bool]:
    scores = {}
    for line in text.splitlines():
        m = re.search(r"(?:^|[^\d])(\d+)\s*[:：]\s*(能|不能)(?![\u4e00-\u9fff])", line)
        if not m:
            continue
        idx, val = int(m.group(1)), m.group(2)
        if 1 <= idx <= n and idx not in scores:
            scores[idx] = (val == "能")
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
    able, unable = [], []
    for i, item in enumerate(candidates, 1):
        if scores.get(i) is None:
            able.append(item)
        elif scores[i]:
            able.append(item)
        else:
            unable.append(item)
    return able + unable
