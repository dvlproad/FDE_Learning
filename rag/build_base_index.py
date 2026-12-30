#!/usr/bin/env python3
"""Step 1-3(本地版): 扫描md -> 切块 -> 构建BM25索引(base_index.json). 无外部模型依赖."""
from __future__ import annotations
import argparse, json, math, re, hashlib
from pathlib import Path
from collections import Counter

from common import tokenize

SELF_DIR = Path(__file__).resolve().parent

def read_md(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4:]
    # 去掉markdown链接中的图片引用噪音，保留文字
    text = re.sub(r"!\[[^\]]*\]\([^\)]*\)", " ", text)
    return text.strip()

def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    paras = re.split(r"\n{2,}", text)
    chunks, cur = [], ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 2 <= size:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            while len(p) > size:
                chunks.append(p[:size])
                p = p[max(0, size - overlap):]
            cur = p
    if cur:
        chunks.append(cur)
    merged, buf = [], ""
    for c in chunks:
        if len(buf) + len(c) < 200:
            buf = (buf + "\n\n" + c).strip()
        else:
            if buf:
                merged.append(buf)
            buf = c
    if buf:
        merged.append(buf)
    return merged or ([text[:size]] if text else [])

def build_index(root: Path) -> dict:
    md_files = sorted([
        p for p in root.rglob("*.md")
        if SELF_DIR not in p.resolve().parents
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ])
    docs = []
    for path in md_files:
        text = read_md(path)
        if not text:
            continue
        rel = str(path.relative_to(root))
        for i, ch in enumerate(chunk_text(text)):
            docs.append({
                "id": hashlib.md5(f"{rel}:{i}".encode()).hexdigest(),
                "source": rel,
                "chunk": i,
                "title": path.stem,
                "text": ch,
            })
    # BM25 stats
    df = Counter()
    doc_tokens = []
    for d in docs:
        toks = tokenize(d["title"] + "\n" + d["text"])
        d["tf"] = dict(Counter(toks))
        d["len"] = len(toks)
        doc_tokens.append(toks)
        for t in set(toks):
            df[t] += 1
    avgdl = (sum(d["len"] for d in docs) / len(docs)) if docs else 0
    index = {
        "meta": {"root": str(root.resolve()), "doc_count": len(md_files), "chunk_count": len(docs), "avgdl": avgdl},
        "df": dict(df),
        "docs": docs,
    }
    return index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="要建索引的语料目录（必选，可指向任意目录，如 /path/to/docs）")
    ap.add_argument("--output", required=True, help="输出的基础索引 JSON 路径（必选，如 rag_data/hexo_architecture/base_index.json）")
    args = ap.parse_args()
    index = build_index(Path(args.root))
    out = Path(args.output)
    out.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    m = index["meta"]
    print(f"indexed_docs={m['doc_count']} chunks={m['chunk_count']} avgdl={m['avgdl']:.1f}")
    print(f"index={out} size={out.stat().st_size/1024/1024:.2f}MB")

if __name__ == "__main__":
    main()
