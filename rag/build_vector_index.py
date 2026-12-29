#!/usr/bin/env python3
"""二期: 用 embedding 模型把 base_index.json 的 chunks 向量化并落盘(vector_index.json)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

from common import embed

def build_vectors(index_path: Path, out_path: Path, model: str, batch: int):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    docs = index["docs"]
    out = {"model": model, "dim": None, "docs": []}
    t0 = time.time()
    for s in range(0, len(docs), batch):
        part = docs[s:s + batch]
        vecs = embed([d["text"] for d in part], model)
        if out["dim"] is None:
            out["dim"] = len(vecs[0])
        for d, v in zip(part, vecs):
            out["docs"].append({
                "id": d["id"], "source": d["source"], "chunk": d["chunk"],
                "title": d["title"], "text": d["text"], "vector": v,
            })
        done = min(s + batch, len(docs))
        print(f"embedded {done}/{len(docs)} ({time.time()-t0:.1f}s)", flush=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out_path} dim={out['dim']} size={out_path.stat().st_size/1024/1024:.2f}MB total={time.time()-t0:.1f}s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-base-index", dest="index", required=True,
                    help="输入的基础索引 JSON（如 rag_data/hexo_architecture/base_index.json）")
    ap.add_argument("--output", required=True, help="输出的向量索引 JSON 路径（必选，如 rag_data/hexo_architecture/vector_index.json）")
    ap.add_argument("--embed-model", dest="model", required=True,
                    help="embedding 模型名（如 bge-m3），需先 ollama pull")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    build_vectors(Path(args.index), Path(args.output), args.model, args.batch)

if __name__ == "__main__":
    main()
