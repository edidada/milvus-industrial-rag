# milvus-industrial-rag

面向工业场景的知识库 RAG 工程：把设备规程、应急预案、点检标准、检修案例等非结构化文档切分并向量化，写入 **Milvus** 向量数据库，再做向量检索并输出带引用的回答。

工程采用 **Poetry 官方 PEP 621 格式**（`pyproject.toml` 的 `[project]` 表 + `poetry-core` 构建后端）。运行时与 CI 都**不走内存后端**：应用代码只通过 `MilvusBackend` 连接 Milvus；CI 与测试使用 Milvus Lite（真实 Milvus 引擎的嵌入式文件模式），生产/本地部署使用 Milvus standalone 服务并支持用户名、密码、数据库与 TLS 配置。

## 工业界 Milvus 应用背景

仓库原有的 `README.txt` 调研指出，工业界对 Milvus 的应用主要集中在非结构化数据的相似性检索，核心场景是能源与工业大模型 RAG：煤矿、电网等场景把实时生产数据、作业规程向量化后存入 Milvus，支撑精准知识问答。原资料记录的数据点（来自 `README.txt`，非本工程压测结果）：

- 143 万条时序数据上，Milvus 写入速度是 MySQL 的 2.4 倍，向量相似度检索延迟稳定在 20 ms 左右；
- 国家电网场景中，基于 Milvus 的意图分类准确率达到 96.3%。

本工程把该场景落成一个可运行、可测试的闭环：工业文档 → 分块 → 向量化 → Milvus（standalone / Lite）→ 检索 → 带引用的回答。

## 架构与模块

```
JSONL 文档
   │  chunking.py（段落合并 + 滑窗 overlap）
   ▼
Chunk ──► embedding.py（HashingEmbedder，纯标准库、确定性）/ http_embedding.py（OpenAI 兼容 Embedding API，生产可选）
   │
   ▼
ingest.py ──► milvus_backend.py（MilvusClient：建集合/索引、load、upsert、search、标量过滤）
   │
   ▼
retrieval.py（HybridRetriever：dense / BM25 lexical / RRF hybrid + 可选 Rerank）──► rag.py（RAGService + 可插拔 Generator）
   │
   ├── evaluation.py（golden QA 评测：recall@k / MRR / nDCG / 引用命中 / 拒答）
   ├── benchmark.py（独立压测集合：写入吞吐 + 并发检索 p50/p95/p99）
   │
   ▼
cli.py（milvus-rag demo / search / ask / ingest / eval / benchmark，全部直连 Milvus）
```

| 模块 | 作用 |
| --- | --- |
| `models.py` | `Document`、`Chunk`、`SearchHit`、`Answer` 数据模型 |
| `chunking.py` | 段落感知切分，超长段落按 `chunk_size` / `overlap` 滑窗；`chunk_id = doc_id#seq` 保证幂等 |
| `embedding.py` | `Embedder` 协议、中英文混合分词（CJK bigram + 英文/数字词）与 `HashingEmbedder` 哈希向量（L2 归一化，离线/CI 占位） |
| `http_embedding.py` | `OpenAICompatibleEmbedder`：调用 OpenAI 兼容 `/embeddings`，支持批处理、`Authorization`、超时、429/5xx/网络瞬态重试退避、维度/有限值/零向量校验与 L2 归一化 |
| `schema.py` | Milvus 集合字段定义（`chunk_id` 主键、`doc_id`/`domain`/`source` 标量过滤字段、`dense_vector`、`sparse_vector`）与过滤字段白名单 |
| `backend.py` | `VectorBackend` 协议与过滤参数校验（不再包含内存后端） |
| `milvus_backend.py` | `MilvusBackend`：用户名/密码/数据库/Token/TLS 地址连接参数，延迟导入 `pymilvus`；`ensure_ready` 建 schema（含 `text` analyzer 与 Milvus `FunctionType.BM25` 稀疏字段）、`AUTOINDEX`+`COSINE` 稠密索引、`SPARSE_INVERTED_INDEX`+`BM25` 稀疏索引并 `load_collection`；`upsert`、`dense_search`、`lexical_search`、`count`、`clear`；过滤表达式白名单且转义 |
| `retrieval.py` | `HybridRetriever` 与 `fuse_rrf`：支持 dense、真 BM25 lexical、dense+BM25 RRF 混合（`hybrid` 优先真实混合，旧 schema 集合自动降级 dense）；可注入 `Reranker` 对候选集重排 |
| `rerank.py` | `Reranker` 协议与 `HTTPReranker`：兼容 Cohere/Jina/vLLM `/rerank` 接口（`model/query/documents/top_n`），解析 `results[].index` 与 `relevance_score`，默认 fail-open 回退检索顺序，可 `--rerank-strict` 失败即报错 |
| `rag.py` | `RAGService`：检索 → 生成；`ExtractiveGenerator` 离线抽取回答并附 `[n]` 引用（按名次先验排序证据），词重叠低于阈值时拒答；`OpenAICompatibleGenerator` 对接 `/chat/completions` 并注入 grounding prompt |
| `ingest.py` | 批量摄取管道，校验批次内重复 `doc_id` 与参数；写入新 chunk 后清理同 `doc_id` 的过期旧 chunk |
| `dataset.py` | 读取包内示例数据 `data/industrial_docs.jsonl` 或外部 JSONL |
| `evaluation.py` | 读取 `data/golden_qa.jsonl`，计算文档级 recall@k / hit_rate@k / MRR@k / nDCG@k、关键词命中、引用支持精确率与拒答率 |
| `benchmark.py` | 在独立压测集合（默认 `industrial_kb_bench`）生成合成 chunk，测量写入吞吐、并发查询 QPS 与 p50/p95/p99；拒绝使用 `industrial_kb` |
| `cli.py` | `milvus-rag` 命令行入口，所有子命令连接真实 Milvus |

## 连接 Milvus（快速开始）

连接参数全部支持命令行参数或环境变量，**密码不要写进仓库**（推荐环境变量）：

| 配置项 | 环境变量 | 命令行参数 | 说明 |
| --- | --- | --- | --- |
| Milvus Address | `MILVUS_RAG_URI` | `--uri` | 如 `http://localhost:19530`；TLS 关闭用 `http://`，开启 TLS 用 `https://` |
| Username | `MILVUS_RAG_USER` | `--user` | 如 `root` |
| Password | `MILVUS_RAG_PASSWORD` | `--password` | 与用户名成对提供 |
| Database | `MILVUS_RAG_DATABASE` | `--database` | 默认 `default` |
| Token（可选） | `MILVUS_RAG_TOKEN` | `--token` | 与用户名密码二选一，提供 Token 时优先使用 Token |
| Collection | — | `--collection` | 默认 `industrial_kb` |
| 向量维度 | — | `--embed-dim` | 默认 `256`，需与集合一致 |
| BM25 分析器 | `MILVUS_RAG_ANALYZER_TYPE` | `--analyzer-type` | 不填时自动选择：standalone 用 `chinese`，Milvus Lite 用 `jieba`（Lite 依赖 `jieba==0.42.1`） |

> 环境变量统一用 `MILVUS_RAG_` 前缀：`pymilvus` 自身在 import 时会读取 `MILVUS_URI` 并按远程 URL 解析，若直接设置 `MILVUS_URI=/path/milvus.db` 用于 Milvus Lite 会在导入阶段报 `Illegal uri`。

```bash
poetry install --extras milvus
export MILVUS_RAG_URI=http://localhost:19530
export MILVUS_RAG_USER=root
export MILVUS_RAG_PASSWORD='<你的密码>'
export MILVUS_RAG_DATABASE=default

# 内置示例文档写入 Milvus 并跑问答演示（会写入/覆盖 industrial_kb 中的示例 chunk）
poetry run milvus-rag demo

# 检索与带引用的回答
poetry run milvus-rag search "主变压器油温超过多少需要报告值班长" --domain power_grid
poetry run milvus-rag ask "齿轮箱振动速度超过多少触发预警" --top-k 3

# 摄入自己的 JSONL 文档
poetry run milvus-rag ingest my_docs.jsonl --collection industrial_kb --embed-dim 256

# 用 golden QA 集评测检索与回答质量（可加 --ignore-domain 测无元数据过滤的纯向量召回）
poetry run milvus-rag eval --top-k 3 --json-report eval-report.json

# 在独立压测集合上测写入吞吐与并发检索延迟（默认结束清理，不会碰 industrial_kb）
poetry run milvus-rag benchmark --chunks 2000 --queries 200 --concurrency 8 \
  --collection industrial_kb_bench
```

### 可选：接入生产 Embedding

不配置 Embedding 参数时使用离线 `HashingEmbedder`（维度由 `--embed-dim` 决定，默认 256）。配置后所有命令（`demo/ingest/search/ask/eval/benchmark`）改用 OpenAI 兼容 `/embeddings` 接口，`--embed-dim` 必须等于模型输出维度，且切换模型后需要重建集合并重新 ingest：

| 环境变量 | 命令行参数 | 说明 |
| --- | --- | --- |
| `MILVUS_RAG_EMBEDDING_BASE_URL` | `--embedding-base-url` | 如 `https://api.example.com/v1` 或 `https://host/v1/embeddings` |
| `MILVUS_RAG_EMBEDDING_MODEL` | `--embedding-model` | 如 `bge-m3`，必须与 base-url 成对提供 |
| `MILVUS_RAG_EMBEDDING_API_KEY` | `--embedding-api-key` | API Key（推荐环境变量） |
| — | `--embedding-timeout` | 超时秒数，默认 30 |
| — | `--embedding-batch-size` | 批大小，默认 64 |
| — | `--embedding-retries` | 瞬态错误重试次数，默认 2 |

```bash
export MILVUS_RAG_EMBEDDING_BASE_URL=https://api.example.com/v1
export MILVUS_RAG_EMBEDDING_MODEL=bge-m3
export MILVUS_RAG_EMBEDDING_API_KEY='<key>'
poetry run milvus-rag ingest my_docs.jsonl --embed-dim 1024
```

> 适配层已通过假 transport 单测（批处理、排序、归一化、瞬态重试退避、4xx 不重试、响应校验），CI 未连接真实 embedding 服务；上线前需做真实 endpoint 联调、模型版本治理与重建评测。

### 可选：接入 Rerank

配置 Rerank 后，会在 dense/BM25/RRF 召回候选集（默认 `candidate_k=12`）之后调用 `/rerank` 重排，再截取 `top_k`。不配置时保持原检索顺序：

| 环境变量 | 命令行参数 | 说明 |
| --- | --- | --- |
| `MILVUS_RAG_RERANK_BASE_URL` | `--rerank-base-url` | 如 `https://api.jina.ai/v1` 或 `https://host/v1/rerank` |
| `MILVUS_RAG_RERANK_MODEL` | `--rerank-model` | 如 `bge-reranker-v2-m3`，必须与 base-url 成对提供 |
| `MILVUS_RAG_RERANK_API_KEY` | `--rerank-api-key` | API Key（推荐环境变量） |
| — | `--rerank-timeout` | 请求超时秒数，默认 15 |
| — | `--rerank-strict` | 默认 fail-open：rerank 故障回退到检索顺序；加此参数则失败直接报错 |

```bash
export MILVUS_RAG_RERANK_BASE_URL=https://api.example.com/v1
export MILVUS_RAG_RERANK_MODEL=bge-reranker-v2-m3
export MILVUS_RAG_RERANK_API_KEY='<key>'
poetry run milvus-rag search "高压开关柜触头温度超过多少需要停电检修？" --domain power_grid
```

> `HTTPReranker` 已通过假 transport 单测（请求格式、结果重排、异常 fail-open/strict、malformed response 校验），CI 未连接真实 rerank 服务，上线前需做真实 endpoint 联调与评测。

### 可选：接入 LLM 生成

未配置 LLM 时 `demo / ask / eval` 使用离线 `ExtractiveGenerator`。配置以下环境变量或对应命令行参数后，改用 OpenAI 兼容的 `/chat/completions` 接口，并在 system prompt 中要求“仅依据资料、无证据拒答、逐句 `[n]` 引用”：

| 环境变量 | 命令行参数 | 说明 |
| --- | --- | --- |
| `MILVUS_RAG_LLM_BASE_URL` | `--llm-base-url` | 如 `https://api.example.com/v1` |
| `MILVUS_RAG_LLM_MODEL` | `--llm-model` | 模型名 |
| `MILVUS_RAG_LLM_API_KEY` | `--llm-api-key` | API Key（推荐环境变量） |
| — | `--llm-timeout` | 请求超时秒数，默认 30 |

```bash
export MILVUS_RAG_LLM_BASE_URL=https://api.example.com/v1
export MILVUS_RAG_LLM_MODEL=your-model
export MILVUS_RAG_LLM_API_KEY='<key>'
poetry run milvus-rag ask "高压开关柜触头温度超过多少需要停电检修？" --domain power_grid
```

JSONL 每行一个文档对象，`doc_id` 与 `text` 必填，`title`、`domain`、`source` 可选：

```json
{"doc_id": "coal_001", "title": "综采工作面作业规程", "domain": "coal_mine", "source": "煤矿作业规程", "text": "当瓦斯浓度达到1.0%时，必须停止工作、撤出人员并切断电源。"}
```

集合字段：`chunk_id`(VARCHAR, 主键)、`doc_id`、`title`、`source`、`domain`、`seq`(INT64)、`text`、`dense_vector`(FLOAT_VECTOR, dim = `--embed-dim`)、`sparse_vector`(SPARSE_FLOAT_VECTOR，由 Milvus BM25 Function 根据 `text` 自动生成)；`dense_vector` 建立 `AUTOINDEX` + `COSINE` 索引，`sparse_vector` 建立 `SPARSE_INVERTED_INDEX` + `BM25` 索引。`text` 字段启用分词器（standalone 为 `chinese`，Milvus Lite 为 `jieba`）。新建集合使用 `consistency_level="Strong"`，且 search/query 请求也带 `Strong` 一致性，保证写入后立即能检索到（避免 Flush/最终一致导致 demo 刚 ingest 完查不到）。仅允许 `doc_id`、`domain`、`source` 参与标量过滤，过滤值中的引号/反斜杠/换行会被拒绝，避免表达式注入。集合已存在但处于 released 状态时会自动 `load_collection`；旧版只有 `dense_vector` 的集合不会原地迁移，`supports_lexical` 自动为 False 并继续走 dense 降级，需要重建集合后重新 ingest 才能启用 BM25。

## GitHub Actions（CI）

`.github/workflows/ci.yml` 在 push 到 `main`、PR 与手动触发时运行，**不使用内存后端**：

1. `actions/checkout`、`actions/setup-python`（版本按 `freshpin resolve` 结果固定；Python 选用 `eol:python` 的 3.14.11，以匹配 Milvus Lite 依赖 `faiss-cpu` 的 wheel 支持范围）；
2. 安装 Poetry（`freshpin resolve pypi:poetry` 版本）；
3. `poetry install --extras milvus-lite`（PEP 621 官方格式项目 + `[dependency-groups] dev` + Milvus Lite）；
4. `poetry build` 产出 sdist/wheel；
5. `poetry run pytest -q`：测试全部走真实 Milvus 引擎（Milvus Lite 文件数据库），`MilvusBackend` 的鉴权参数、schema、过滤表达式、upsert/search/count/clear 都直接验证；
6. `MILVUS_RAG_URI=/tmp/ci-milvus-lite.db poetry run milvus-rag demo`：CLI 直连 Milvus 引擎写入示例文档并问答；
7. 在独立 Milvus Lite 文件库上执行 `milvus-rag ingest` + `milvus-rag eval`，输出 golden QA 评测指标与 JSON 报告；
8. 全新 venv 安装 wheel 并执行 `milvus-rag --help` 冒烟验证。

## 生产化说明与当前边界

> 严格的生产环境对标评估、阻断项与验收门禁见 [`docs/production-readiness.md`](docs/production-readiness.md)：当前为 POC 级（23.5/100），不具备生产上线条件。阶段 0 的真实 Milvus 基线与压测记录见 [`docs/phase0-baseline.md`](docs/phase0-baseline.md)。

- `HashingEmbedder` 是离线占位实现，用于让 CI 和演示无外部模型依赖；已提供 `OpenAICompatibleEmbedder` 适配层，但 CI 只做了假 transport 单测，生产环境需配置真实 BGE/托管 Embedding API、验证 `--embed-dim` 与模型维度一致后重新 ingest，并补充模型版本/重建流程。
- `ExtractiveGenerator` 是离线抽取式回退，当前用问题与句子的词重叠阈值（默认 0.2）触发拒答，仅能作为启发式兜底；生产环境应使用 `OpenAICompatibleGenerator` 或实现 `rag.Generator` 协议并注入 `RAGService`。`OpenAICompatibleGenerator` 已通过假 transport 单测，但 CI 未连接真实 LLM 服务，上线前需做真实 endpoint 联调与评测。
- `MilvusBackend` 已实现真实 dense + BM25 稀疏检索与标量过滤；新集合默认启用 BM25 与 RRF `hybrid`。Rerank 已提供可注入的 `Reranker` 协议与 `HTTPReranker` 适配层，但默认关闭且尚未用真实 rerank endpoint 验证；无过滤场景下 BM25 跨域关键词噪声仍需通过元数据过滤与真实 rerank 校准解决。
- `ingest` 现在会先写入新 chunk，再按 `doc_id` 查询并删除旧 chunk id 中不再出现的过期 chunk；仍缺文档版本、内容哈希、原子切换与回滚能力，生产环境需补齐。