# FDE_Learning

本仓库存放 FDE（Forward Deployed Engineer）方向的**独立示例工程**：脚本按工程放各自子目录，示例数据按工程放同名 `_data/` 目录（如 `rag/` 与 `rag_data/`），彼此独立。后续新增其他示例工程时，在下方「工程一览」补一行，并在本 README 追加对应小节即可。

## 工程一览

| 目录 | 内容 | 说明 |
|------|------|------|
| `rag/` | 通用本地 RAG 工程 | 对任意 Markdown 目录做 BM25 + bge-m3 混合检索、RRF 融合、可选 Ollama 生成与检索评测 |

## rag/：通用本地 RAG 工程

本节只列 `rag/` 目录下可直接执行的命令与参数。原理、分期路线、切块/调参、基线与选型等知识点见博客：

- [《本地 RAG 工程：从零搭建与评测》](https://dvlproad.github.io/FDE/RAG/从零搭建本地RAG/) — 完整原理、各期实现、参数设计、基线与技术选型
- [《Ollama》](https://dvlproad.github.io/AI/AIGC/Ollama/) — 本地模型服务与 `ollama run` / `--think` 背景
- [《FDE教程》](https://dvlproad.github.io/AI/FDE教程/) — FDE 交付方法论与示例工程定位

脚本语料无关；每份语料的索引与题库按目录隔离，放在 `rag_data/<语料名>/` 下（当前示例为 `rag_data/hexo_architecture/`，对应 `--root ../../dvlproadHexo/source/_posts/Architecture架构`）。处理其他目录时新建 `rag_data/<语料名>/`，把命令里的 `--root` 与三个 JSON 路径换过去即可，互不覆盖。

以下命令均在仓库根目录 `/Users/qian/Project/Github/FDE_Learning` 下执行。

### 1. 构建索引（`--root` 指向任意语料目录，`--output` 指定产物路径，均必选）
```bash
# 一期：BM25 倒排索引 -> base_index.json
python3 rag/build_base_index.py \
  --root ../../dvlproadHexo/source/_posts/Architecture架构 \
  --output rag_data/hexo_architecture/base_index.json

# 二期 2.1：先拉建向量需要的 embedding 模型，并使用改模型 -> vector_index.json
python3 rag/build_vector_index.py \
  --from-base-index rag_data/hexo_architecture/base_index.json \
  --embed-model bge-m3 \
  --output rag_data/hexo_architecture/vector_index.json
```

### 2. 检索（仅召回上下文，不生成）
```bash
# 用 bm25,vector，他们会通过 RRF 算法融合
python3 rag/query.py "单例怎么写" \
  --retrieve-mode bm25,vector \
  --retrieve-base-index-file rag_data/hexo_architecture/base_index.json \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json \
  --rerank-method none

# 只用 bm25
python3 rag/query.py "单例怎么写" \
  --retrieve-mode bm25 \
  --retrieve-base-index-file rag_data/hexo_architecture/base_index.json \
  --rerank-method none

# 只用纯向量
python3 rag/query.py "单例怎么写" \
  --retrieve-mode vector \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json \
  --rerank-method none
```
- `--retrieve-mode`（必选，管检索）：`bm25` / `vector` / `bm25,vector`（组合=两路 RRF 融合）；`--rrf-k` 默认 10；`--top-k` 默认 5
- `--rerank-method`（必选，管重排）：`none`（不重排，走原 RRF）/ `llm-yesno`（能不能版：用 `--rerank-model` 指定的 Ollama 模型对候选池逐块判断「能/不能」，只把判「不能」的块往后移）/ `llm-score`（分数版：实测较差已淘汰，传了提示改用 `llm-yesno`）/ `cross-encoder`（路线 B，尚未实现）；`--rerank-model` 仅在 `llm-yesno` 时生效，不传默认 `qwen3.5:4b`；`--rerank-votes` 在 `llm-yesno` 时必填（1=单轮，>1 时多轮判断、只有每轮都判「不能」的块才往后移），其余模式不必传、传了忽略
- 索引文件按模式条件必选（无默认，从命令看出读写哪份）：含 `bm25` 传 `--retrieve-base-index-file`，含 `vector` 传 `--retrieve-vector-index-file`；漏传报错退出码 2，不含该模式却传了则 stderr 提醒并忽略
- `--source-path-style`（可选，默认 `rel`）：引用来源路径样式，`rel`=相对语料目录路径、`abs`=绝对路径（由索引 `meta.root` + `source` 拼出，`build_base_index.py` 建索引时把 `--root` 解析成绝对路径存入 `meta.root`，任意 cwd 运行均有效）、`name`=只取文件名

### 3. 检索 + 生成答案（可选，本地 Ollama）
```bash
ollama pull qwen3.5:4b
python3 rag/query.py "单例怎么写" \
  --retrieve-mode bm25,vector \
  --retrieve-base-index-file rag_data/hexo_architecture/base_index.json \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json \
  --generate-model qwen3.5:4b \
  --generate-think false \
  --rerank-method none
```
- 不传 `--generate-model`：只输出命中片段与来源，不调模型（无需传 `--generate-think`）
- 传 `--generate-model <模型名>`：把检索上下文拼成 prompt 调用 `ollama run --think=<值> <模型名>` 生成（**此时 `--generate-think` 必传**，漏传报错退出码 2）
- `--generate-think`（别名 `--think`，配合 `--generate-model` 必填）：填 `false` 关闭思考（日常推荐，约 13 秒干净输出）；填 `true` 开启思考（会慢、输出含 `Thinking...`，仅供调试）。不传 `--generate-model` 却传了它时 stderr 提醒并忽略

### 4. 评测检索质量
```bash
# bm25,vector		Hit@1=90.91% Hit@3=100% MRR@5=0.955
python3 rag/eval_retrieve.py \
  --question-file rag_data/hexo_architecture/eval_questions.json \
  --eval-target retrieve \
  --retrieve-mode bm25,vector \
  --retrieve-base-index-file rag_data/hexo_architecture/base_index.json \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json \
  --rerank-method none

# bm25					MRR@5=0.909
python3 rag/eval_retrieve.py \
  --question-file rag_data/hexo_architecture/eval_questions.json \
  --eval-target retrieve \
  --retrieve-mode bm25 \
  --retrieve-base-index-file rag_data/hexo_architecture/base_index.json \
  --rerank-method none
  
# vector				纯向量：MRR@5=0.941
python3 rag/eval_retrieve.py \
  --question-file rag_data/hexo_architecture/eval_questions.json \
  --eval-target retrieve \
  --retrieve-mode vector \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_index.json \
  --rerank-method none

# 验索引（对比不同模型建的向量索引）：固定 --retrieve-mode vector 不变，只换索引文件
python3 rag/eval_retrieve.py \
  --question-file rag_data/hexo_architecture/eval_questions.json \
  --eval-target retrieve \
  --retrieve-mode vector \
  --retrieve-vector-index-file rag_data/hexo_architecture/vector_<其他模型>.json \
  --rerank-method none
```

- `--retrieve-mode`（必选）：`bm25` / `vector` / `bm25,vector`。
- `--question-file`（别名 `--questions`，必选）：评测题库 JSON 路径，如 `rag_data/hexo_architecture/eval_questions.json`；无默认，从命令即可看清分数对应哪套题。
- `--eval-target`（必选）：`retrieve`（评②检索方式，固定索引改检索参数时选它）/ `index`（验①索引，固定检索参数换索引文件时选它）。它**不改变算分逻辑**，只在分数下方打印本次真实加载的索引路径、向量模型名、`rrf_k` 以及对应的「读分提示」。**未填或填了其他值（包括想评③生成答案）时不跑检索、直接报错退出（退出码 2）**，并在终端打印中文指引：教你评①该填 `index`、评②该填 `retrieve` 各自怎么固定变量，并明确提示③生成答案不在本脚本、请使用暂未实现的其他脚本（`eval_generate.py` 尚未实现）。

### 5. 代码文件分工
- 命令脚本（可直接 `python3` 运行）：`build_base_index.py`、`build_vector_index.py`、`query.py`、`eval_retrieve.py`
- 公共库（被 import，不直接运行）：`common.py`（`tokenize` 分词、`embed` 向量化，建索引与检索共用）；`common_retriever.py`（`parse_modes`、`check_index_files`、`search` 及 BM25/向量打分与 RRF 融合，供 `query.py` 和 `eval_retrieve.py` 共用）
