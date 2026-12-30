#!/usr/bin/env python3
"""评测检索质量（①②，不评③）：Hit@1/3/5、MRR@5，逐条列出命中来源；与将来评③的 eval_generate.py 对应。"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from common_retriever import check_index_files, check_rerank_method, parse_modes, search
from rerank import RERANK_METHODS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieve-base-index-file", dest="index",
                    help="BM25 基础索引 JSON 路径；--retrieve-mode 含 bm25 时必选（如 rag_data/hexo_architecture/base_index.json）")
    ap.add_argument("--retrieve-vector-index-file", dest="vectors",
                    help="向量索引 JSON 路径；--retrieve-mode 含 vector 时必选（如 rag_data/hexo_architecture/vector_index.json）")
    ap.add_argument("--retrieve-mode", "--mode", dest="retrieve_mode",
                    type=parse_modes,
                    help="检索方式（必选）：bm25 / vector / bm25,vector")
    ap.add_argument("--eval-target", dest="eval_target", metavar="{index,retrieve}",
                    help="评估目标（必选，不改变算分逻辑，只决定打印哪种读分提示）：index=评估①索引（固定检索参数只换索引）/ retrieve=评估②检索（固定索引只改检索参数）；不支持评估③生成答案")
    ap.add_argument("--rrf-k", type=int, default=10)
    ap.add_argument("--rerank-method", required=True, choices=RERANK_METHODS, metavar="{none,llm-yesno,llm-score,cross-encoder}",
                    help="重排方式（必选）：none=不重排（走原 RRF）；llm-yesno=能不能版（用 --rerank-model 指定的 Ollama 模型逐块判断能/不能，只把判不能的块往后移）；llm-score=分数版（已淘汰，提示改用 llm-yesno）；cross-encoder=尚未实现")
    ap.add_argument("--rerank-model",
                    help="--rerank-method llm-yesno 用的 Ollama 模型名（不传默认 qwen3.5:4b）")
    ap.add_argument("--rerank-votes", type=int,
                    help="--rerank-method llm-yesno 时必填：判断轮数（1=单轮；>1 时多轮判断，只有每轮都判「不能」的块才往后移）")
    ap.add_argument("--question-file", "--questions", dest="questions",
                    help="评测题库 JSON 路径（必选）：如 rag_data/hexo_architecture/eval_questions.json")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    if args.eval_target not in ("index", "retrieve"):
        if args.eval_target is None:
            head = "缺少必选参数 --eval-target。本脚本只评估①索引和②检索，不评估③生成答案。"
        else:
            head = f"--eval-target 取值 '{args.eval_target}' 无效。本脚本只评估①索引和②检索，不评估③生成答案。"
        lines = [
            head,
            "  你要评估①②时这样填（两者算分完全相同，都是检索命中率 Hit@1/3/5 与 MRR@5，该参数只改读分提示）：",
            "    评估① 索引好不好 → 加 --eval-target index",
            "        做法：固定 --retrieve-mode（如 vector）等检索参数不变，只换 --retrieve-vector-index-file / --retrieve-base-index-file 对比分数。",
            "    评估② 检索方式/参数好不好 → 加 --eval-target retrieve",
            "        做法：固定索引文件不变，只改 --retrieve-mode（bm25 / vector / bm25,vector）或 --rrf-k 对比分数。",
            "    评估③ 生成答案质量（模型回答准不准）→ 不在本脚本 eval_retrieve.py 里，请使用暂未实现的其他脚本（eval_generate.py 尚未实现；现阶段请用 query.py --generate-model 人工核对答案与引用）。",
        ]
        if args.retrieve_mode is None:
            lines.append("  另外：你还漏了必选参数 --retrieve-mode（取值：bm25 / vector / bm25,vector）。")
        print("\n".join(lines), file=sys.stderr)
        sys.exit(2)
    if args.retrieve_mode is None:
        print("缺少必选参数 --retrieve-mode（取值：bm25 / vector / bm25,vector）。", file=sys.stderr)
        sys.exit(2)
    if args.questions is None:
        print("缺少必选参数 --question-file（别名 --questions）：请显式指定评测题库 JSON，例如 --question-file rag_data/hexo_architecture/eval_questions.json。", file=sys.stderr)
        sys.exit(2)
    check_index_files(args.retrieve_mode, args.index, args.vectors)
    check_rerank_method(args.rerank_method, args.rerank_model, args.rerank_votes)
    mode_str = ",".join(sorted(args.retrieve_mode))

    index = json.loads(Path(args.index).read_text(encoding="utf-8")) if "bm25" in args.retrieve_mode else None
    vectors = json.loads(Path(args.vectors).read_text(encoding="utf-8")) if "vector" in args.retrieve_mode else None
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    n = len(cases)
    if n == 0:
        print("题库为空，无法计算 Hit/MRR，请补题后再评测。", file=sys.stderr)
        sys.exit(2)
    if n < 5:
        print(f"[提示] 题库仅 {n} 题，分数波动大、统计意义不足，建议补题（照常出分）。", file=sys.stderr)

    hit = {k: 0 for k in (1, 3, 5)}
    rr = 0.0
    fails = []
    for case in cases:
        q, expect = case["q"], set(case["expect"])
        results, _ = search(index, q, top_k=max(args.top_k, 5), mode=mode_str,
                            vectors=vectors, rrf_k=args.rrf_k,
                            rerank_method=args.rerank_method, rerank_model=args.rerank_model,
                            rerank_votes=args.rerank_votes)
        sources = [d["source"] for _, d in results]
        rank = next((i + 1 for i, s in enumerate(sources) if s in expect), None)
        if rank:
            for k in hit:
                if rank <= k:
                    hit[k] += 1
            rr += 1 / rank
            status = f"OK@rank{rank}"
        else:
            status = "MISS"
            fails.append((q, expect, sources[:3]))
        print(f"{status:9} | {q} -> top1={sources[0] if sources else '-'}")

    rerank_info = f" rerank={args.rerank_method}" + (f"({args.rerank_model or 'qwen3.5:4b'}" + (f",votes={args.rerank_votes}" if args.rerank_votes > 1 else "") + ")" if args.rerank_method == "llm-yesno" else "") if args.rerank_method != "none" else ""
    print(f"\n共 {n} 题 questions={args.questions} mode={mode_str} top_k={args.top_k} rrf_k={args.rrf_k}{rerank_info}")
    print(f"Hit@1={hit[1]/n:.2%}  Hit@3={hit[3]/n:.2%}  Hit@5={hit[5]/n:.2%}  MRR@5={rr/n:.3f}")
    base_info = os.path.relpath(args.index) if "bm25" in args.retrieve_mode else "未加载"
    vec_info = f"{os.path.relpath(args.vectors)} (model={vectors['model']})" if vectors is not None else "未加载"
    if args.eval_target == "index":
        print(f"[评估目标：① 索引] 本次固定检索参数：mode={mode_str}, top_k={args.top_k}, rrf_k={args.rrf_k}")
        print(f"  本次加载索引：基础索引={base_info}；向量索引={vec_info}")
        print("  读分提示：与其他索引对比时，请保持上述 mode/top_k/rrf_k 完全不变、只更换索引文件；若检索方式也变了，分数差异不能单独归因于索引质量。")
    else:
        print(f"[评估目标：② 检索] 本次使用索引：基础索引={base_info}；向量索引={vec_info}")
        print("  读分提示：与其他检索方式/参数对比时，请保持上述索引文件不变、只改 --retrieve-mode 或 --rrf-k；若同时换了索引，分数差异来源会被混淆。")
    if fails:
        print(f"\n未命中 {len(fails)} 条：")
        for q, expect, got in fails:
            print(f"  - {q}\n      期望={sorted(expect)}\n      实际={got}")

if __name__ == "__main__":
    main()
