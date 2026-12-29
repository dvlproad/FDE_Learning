#!/usr/bin/env python3
"""建索引与检索共用的底层函数：分词 tokenize、文本向量化 embed（建库与查询共用同一套表示）。"""
from __future__ import annotations
import json, re, urllib.request

OLLAMA_URL = "http://localhost:11434/api/embed"

def tokenize(text: str) -> list[str]:
    text = text.lower()
    # 英文/数字词 + 中文单字与二元gram
    en = re.findall(r"[a-z0-9_]+", text)
    zh = re.findall(r"[\u4e00-\u9fff]+", text)
    tokens = list(en)
    for seq in zh:
        tokens.extend(list(seq))
        tokens.extend([seq[i:i+2] for i in range(len(seq)-1)])
    return tokens

def embed(texts: list[str], model: str) -> list[list[float]]:
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["embeddings"]
