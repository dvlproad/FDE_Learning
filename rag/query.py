#!/usr/bin/env python3
"""Step 4: 检索 + 组装上下文（可选调用ollama生成）."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

from common_retriever import check_index_files, check_rerank_method, parse_modes, search
from rerank import RERANK_METHODS

def format_context(results):
    parts = []
    for i, (s, d) in enumerate(results, 1):
        parts.append(f"[{i}] source: {d['source']} (chunk {d['chunk']}, score={s:.2f})\n{d['text']}")
    return "\n\n---\n\n".join(parts)

def source_display(d: dict, index, style: str) -> str:
    if style == "name":
        return Path(d["source"]).name
    if style != "abs" or index is None:
        return d["source"]
    root = index.get("meta", {}).get("root")
    if not root:
        return d["source"]
    return str((Path(root) / d["source"]).resolve())

def build_prompt(question: str, context: str) -> str:
    return f"""你是一个严谨的技术文档助手。只能基于下面提供的资料回答问题；如果资料不足以回答，请明确说“资料中未找到明确说明”。
回答时在关键结论后标注引用编号，如 [1][2]。

【资料】
{context}

【问题】
{question}

【回答】"""

def call_ollama(prompt: str, model: str, think: str) -> str:
    p = subprocess.run(["ollama", "run", f"--think={think}", model], input=prompt, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip() or "ollama run failed")
    return p.stdout.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question_text", nargs="?", help="要提问的问题文本")
    ap.add_argument("--retrieve-base-index-file", dest="index",
                    help="BM25 基础索引 JSON 路径；--retrieve-mode 含 bm25 时必选（如 rag_data/hexo_architecture/base_index.json）")
    ap.add_argument("--retrieve-vector-index-file", dest="vectors",
                    help="向量索引 JSON 路径；--retrieve-mode 含 vector 时必选（如 rag_data/hexo_architecture/vector_index.json）")
    ap.add_argument("--retrieve-mode", "--mode", dest="retrieve_mode",
                    type=parse_modes, required=True,
                    help="检索方式（必选）：bm25 / vector / bm25,vector")
    ap.add_argument("--rrf-k", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--rerank-method", required=True, choices=RERANK_METHODS, metavar="{none,llm-yesno,llm-score,cross-encoder}",
                    help="重排方式（必选）：none=不重排（走原 RRF）；llm-yesno=能不能版（用 --rerank-model 指定的 Ollama 模型逐块判断能/不能，只把判不能的块往后移）；llm-score=分数版（已淘汰，提示改用 llm-yesno）；cross-encoder=尚未实现")
    ap.add_argument("--rerank-model",
                    help="--rerank-method llm-yesno 用的 Ollama 模型名（不传默认 qwen3.5:4b）")
    ap.add_argument("--rerank-votes", type=int,
                    help="--rerank-method llm-yesno 时必填：判断轮数（1=单轮；>1 时多轮判断，只有每轮都判「不能」的块才往后移）")
    ap.add_argument("--generate-model", "--model", dest="generate_model",
                    help="生成用的 ollama 模型名；不传则只检索不生成")
    ap.add_argument("--generate-think", "--think", dest="generate_think",
                    help="生成模型的思考开关：传了 --generate-model 时必传（false 关闭 / true 或模型支持的等级如 low/high）；纯检索无需传")
    ap.add_argument("--source-path-style", choices=("abs", "rel", "name"), default="rel", metavar="{abs,rel,name}",
                    help="引用来源路径样式（默认 rel）：rel=相对语料目录路径；abs=绝对路径（由索引 meta.root 与 source 拼出）；name=只取文件名")
    args = ap.parse_args()

    if args.generate_model and args.generate_think is None:
        print("缺少必选参数 --generate-think：已传 --generate-model 生成答案，需显式指定是否开启思考（避免隐式默认导致超时或混入思考文本）。", file=sys.stderr)
        print("  日常推荐关闭思考：加 --generate-think false", file=sys.stderr)
        print("  调试研究开启思考（输出含 Thinking...、耗时分钟级）：加 --generate-think true", file=sys.stderr)
        sys.exit(2)
    if not args.generate_model and args.generate_think is not None:
        print("[提示] --generate-think 仅在传了 --generate-model 时生效，本次只检索已忽略该参数。", file=sys.stderr)
    check_index_files(args.retrieve_mode, args.index, args.vectors)
    check_rerank_method(args.rerank_method, args.rerank_model, args.rerank_votes)

    if not args.question_text:
        args.question_text = input("问题> ").strip()
    if not args.question_text:
        print("empty question"); sys.exit(1)

    index = json.loads(Path(args.index).read_text(encoding="utf-8")) if "bm25" in args.retrieve_mode else None
    vectors = json.loads(Path(args.vectors).read_text(encoding="utf-8")) if "vector" in args.retrieve_mode else None
    results, q_tokens = search(index, args.question_text, top_k=args.top_k, mode=",".join(sorted(args.retrieve_mode)),
                               vectors=vectors, rrf_k=args.rrf_k,
                               rerank_method=args.rerank_method, rerank_model=args.rerank_model,
                               rerank_votes=args.rerank_votes)
    if not results:
        print("未检索到相关内容。")
        sys.exit(0)

    context = format_context(results)
    if not args.generate_model:
        rerank_info = f" rerank={args.rerank_method}" + (f"({args.rerank_model or 'qwen3.5:4b'}" + (f",votes={args.rerank_votes}" if args.rerank_votes > 1 else "") + ")" if args.rerank_method == "llm-yesno" else "") if args.rerank_method != "none" else ""
        print(f"[检索] mode={','.join(sorted(args.retrieve_mode))} tokens={q_tokens[:20]}{'...' if len(q_tokens)>20 else ''} 命中={len(results)}{rerank_info}\n")
        print(context)
        print("\n---\n引用来源：")
        for i, (s, d) in enumerate(results, 1):
            print(f"[{i}] {source_display(d, index, args.source_path_style)} (chunk {d['chunk']})")
        print("\n[提示] 传 --generate-model <模型名> --generate-think false 可调用本地 ollama 生成答案。")
        return

    prompt = build_prompt(args.question_text, context)
    print(f"[检索] 命中={len(results)}，调用 ollama 模型={args.generate_model}（think={args.generate_think}）...\n")
    answer = call_ollama(prompt, args.generate_model, args.generate_think)
    print(answer)
    print("\n---\n引用来源：")
    for i, (s, d) in enumerate(results, 1):
        print(f"[{i}] {source_display(d, index, args.index, args.show_source_path)} (chunk {d['chunk']})")

if __name__ == "__main__":
    main()
