# milvus-industrial-rag

面向工业场景的知识库 RAG 演示工程：把设备规程、应急预案、点检标准、检修案例等非结构化文档切分并向量化，写入 Milvus 风格的向量存储，再做稠密 + 词法混合检索（RRF 融合）并输出带引用的回答。

工程采用 **Poetry 官方 PEP 621 格式**（`pyproject.toml` 的 `[project]` 表 + `poetry-core` 构建后端），CI 在 GitHub Actions 中完成 `poetry install`、`poetry build`、`pytest` 与离线演示；**CI 与本地离线演示都不需要启动 Milvus 服务**。

## 工业界 Milvus 应用背景

仓库原有的 `README.txt` 调研指出，工业界对 Milvus 的应用主要集中在非结构化数据的相似性检索，核心场景是能源与工业大模型 RAG：煤矿、电网等场景把实时生产数据、作业规程向量化后存入 Milvus，支撑精准知识问答。原资料记录的数据点（来自 `README.txt`，非本工程压测结果）：

- 143 万条时序数据上，Milvus 写入速度是 MySQL 的 2.4 倍，向量相似度检索延迟稳定在 20 ms 左右；
- 国家电网场景中，基于 Milvus 的意图分类准确率达到 96.3%。

本工程把该场景落成一个可运行、可测试的最小闭环：工业文档 → 分块 → 向量化 → 向量库（Milvus / 内存后端）→ 混合检索 → 带引用的回答。

## 架构与模块

```
JSONL 文档
   │  chunking.py（段落合并 + 滑窗 overlap）
   ▼
Chunk ──► embedding.py（HashingEmbedder，纯标准库、确定性）
   │
   ▼
ingest.py ──► backend.py（InMemoryBackend：cosine + BM25）
          └─► milvus_backend.py（MilvusBackend：MilvusClient，稠密向量 + 标量过滤）
   │
   ▼
retrieval.py（dense / lexical / hybrid + RRF 融合）──► rag.py（RAGService + 可插拔 Generator）
   │
   ▼
cli.py（milvus-rag demo / search / ask / ingest）
```

| 模块 | 作用 |
| --- | --- |
| `models.py` | `Document`、`Chunk`、`SearchHit`、`Answer` 数据模型 |
| `chunking.py` | 段落感知切分，超长段落按 `chunk_size` / `overlap` 滑窗；`chunk_id = doc_id#seq` 保证幂等 |
| `embedding.py` | 中英文混合分词（CJK bigram + 英文/数字词）与哈希向量，L2 归一化 |
| `schema.py` | Milvus 集合字段定义（`chunk_id` 主键、`doc_id`/`domain`/`source` 标量过滤字段、`dense_vector`）与过滤字段白名单 |
| `backend.py` | `VectorBackend` 协议 + `InMemoryBackend`（稠密 cosine、BM25 词法检索、标量过滤、幂等 upsert） |
| `milvus_backend.py` | `MilvusBackend`：延迟导入 `pymilvus`，`ensure_ready` 建 schema/索引，`upsert`、`search`、`count`、`clear`，过滤表达式白名单且转义 |
| `retrieval.py` | `HybridRetriever` 与 `fuse_rrf`：稠密、词法或 RRF 融合模式 |
| `rag.py` | `RAGService`：检索 → 生成；默认 `ExtractiveGenerator` 离线抽取回答并附 `[n]` 引用，可注入任意 LLM `Generator` |
| `ingest.py` | 批量摄取管道，校验批次内重复 `doc_id` 与参数 |
| `dataset.py` | 读取包内示例数据 `data/industrial_docs.jsonl` 或外部 JSONL |
| `cli.py` | `milvus-rag` 命令行入口 |

## 快速开始（不运行 Milvus）

```bash
poetry install
poetry run milvus-rag demo
```

`demo` 使用内置 8 篇工业示例文档（煤矿、电网、风电、钢铁、化工、检修案例），默认走 `InMemoryBackend` 混合检索，不连接任何 Milvus 服务。其他离线命令：

```bash
poetry run milvus-rag search "主变压器油温超过多少需要报告值班长" --domain power_grid
poetry run milvus-rag ask "齿轮箱振动速度超过多少触发预警" --mode lexical
poetry run milvus-rag search "轴承温度超过多少切换备用泵" --data my_docs.jsonl
```

JSONL 每行一个文档对象，`doc_id` 与 `text` 必填，`title`、`domain`、`source` 可选：

```json
{"doc_id": "coal_001", "title": "综采工作面作业规程", "domain": "coal_mine", "source": "煤矿作业规程", "text": "当瓦斯浓度达到1.0%时，必须停止工作、撤出人员并切断电源。"}
```

## 接入真实 Milvus（部署时，可选）

```bash
poetry install --extras milvus   # 安装 pymilvus（版本由 freshpin 固定）
poetry run milvus-rag ingest my_docs.jsonl \
  --uri http://localhost:19530 --collection industrial_kb --embed-dim 256
poetry run milvus-rag ask "主变压器油温超过多少需要报告值班长" \
  --backend milvus --uri http://localhost:19530 --collection industrial_kb --domain power_grid
```

集合字段：`chunk_id`(VARCHAR, 主键)、`doc_id`、`title`、`source`、`domain`、`seq`(INT64)、`text`、`dense_vector`(FLOAT_VECTOR, dim = `--embed-dim`)；`dense_vector` 建立 `AUTOINDEX`、`COSINE` 度量索引。仅允许 `doc_id`、`domain`、`source` 参与标量过滤，过滤值中的引号/反斜杠/换行会被拒绝，避免表达式注入。

## GitHub Actions（CI）

`.github/workflows/ci.yml` 在 push 到 `main`、PR 与手动触发时运行：

1. `actions/checkout`、`actions/setup-python`（版本均按 `freshpin resolve` 结果固定）；
2. 安装 Poetry（`freshpin resolve pypi:poetry` 版本）；
3. `poetry install`（PEP 621 官方格式项目 + `[dependency-groups] dev`）；
4. `poetry build` 产出 sdist/wheel；
5. `poetry run pytest -q`；
6. `poetry run milvus-rag demo` 离线演示；
7. 在全新 venv 中安装构建出的 wheel 并运行 `milvus-rag demo` 冒烟验证。

**CI 不启动 Milvus**：核心逻辑用 `InMemoryBackend` 测试；`MilvusBackend` 的建表、索引参数、upsert 行构造、search 参数与过滤表达式由注入的 `FakeMilvusClient` 验证，`pymilvus` 仅作为可选额外依赖。

## 生产化说明与当前边界

- `HashingEmbedder` 是离线占位实现，用于让 CI 和演示无外部依赖；生产环境应替换为 BGE / sentence-transformers / 托管 Embedding API，并保持与集合 `embed_dim` 一致后重新 ingest。
- `ExtractiveGenerator` 是离线抽取式回退，不含大模型；生产环境实现 `rag.Generator` 协议并注入 `RAGService` 即可（例如把 `Answer.hits` 拼成带引用的上下文交给 LLM）。
- `MilvusBackend` 当前仅实现稠密向量检索 + 标量过滤；`hybrid` 模式在 Milvus 后端自动降级为 dense（`lexical` 模式会明确报错）。
- 文档更新后 chunk 按 `chunk_id` 幂等覆盖；若同一文档切出的 chunk 数量减少，生产环境需要额外按 `doc_id` 删除旧 chunk 后再 upsert。