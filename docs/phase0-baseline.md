# 阶段 0 基线记录：golden QA 评测与真实 Milvus 压测

- 记录日期：2026-12-30
- 环境：WSL Ubuntu + Milvus standalone 3.0.8（`http://localhost:19530`，`database=default`，开启用户名密码认证）
- 向量化：`HashingEmbedder`，256 维，COSINE；集合 `industrial_kb` 已有 8 篇示例文档、8 个 chunk
- 生成：`ExtractiveGenerator`（离线抽取式，无 LLM）
- 一致性：Strong

> 本次基线只用于建立可量化起点，不代表生产级效果或容量承诺。

## 1. Golden QA 评测基线

内置评测集 `src/milvus_industrial_rag/data/golden_qa.jsonl` 共 23 条：19 条可回答问题（覆盖 6 个业务域、19 篇期望证据）、4 条不可回答问题（语料中无答案或领域外）。

命令：

```bash
# 使用问题自带的 domain 元数据过滤（默认 hybrid：dense + BM25 RRF）
poetry run milvus-rag eval --top-k 3 --json-report eval-report.json

# 不使用 domain 过滤，测纯召回
poetry run milvus-rag eval --top-k 3 --ignore-domain --json-report eval-report-unfiltered.json

# 指定检索模式对比：dense / lexical(BM25) / hybrid
poetry run milvus-rag eval --mode dense --top-k 3
```

真实 Milvus 3.0.8 上的结果（2026-12-30 重建 `industrial_kb` 为新 schema 后复测）：

| 指标 | dense + domain 过滤 | dense 无过滤 | BM25 lexical + 过滤 | hybrid RRF + 过滤 | hybrid RRF 无过滤 |
| --- | ---: | ---: | ---: | ---: | ---: |
| recall@3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| hit_rate@3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MRR@3 | 0.9737 | 0.9737 | 1.0000 | 0.9737 | 0.9737 |
| nDCG@3 | 0.9806 | 0.9806 | 1.0000 | 0.9806 | 0.9806 |
| keyword_exact | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| keyword_coverage | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| citation_support_precision | 0.9737 | 0.8684 | 0.9737 | 0.9737 | 0.8158 |
| citation_doc_coverage | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| false_refusal_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| unanswerable_refusal_rate | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

结果解读（严格口径）：

1. **召回率接近满分主要因为语料只有 8 篇且问题与原文关键词高度重合**，不能外推到生产；生产 golden set 必须来自真实业务问题并覆盖长尾表述、同义改写、多跳与表格。
2. **不可回答问题的拒答率已从 0% 提升到 100%**：`ExtractiveGenerator` 增加了问题-句子词重叠门控（默认 `min_overlap=0.2`），低于阈值直接返回拒答文案。但这只是词汇重叠启发式，不等于生产级无答案识别；仍需真实 LLM grounding、rerank 相关性阈值与独立留出集验证。
3. **BM25 已真实生效**：`milvus-rag search --mode lexical "瓦斯浓度超限撤出人员"` 在真实 Milvus 返回 `coal_002`（BM25 score 6.09）与 `coal_001`（5.68）；`hybrid` 返回 RRF 融合结果。带 domain 过滤的 hybrid 指标与 dense 持平，但无过滤时 citation_support_precision 从 dense 的 0.8684 降到 0.8158：BM25 会召回跨域关键词匹配，说明**元数据过滤与后续 rerank 是生产必需**，不能把 BM25 接入当作质量闭环完成。
4. **RRF 融合分数量级很小**（约 0.032），抽取式生成器原先直接加上 `hit.score` 会导致 hybrid 的答案选择与 dense 不一致；已改为按命中名次的固定先验（第 1 名 0.2、第 2 名 0.1…）排序证据句，使 dense 与 hybrid 生成质量一致。该先验仍是启发式，不代替 rerank。
5. **引用支持精确率小于 1**：top-3 命中了非期望文档，抽取式生成器仍会引用这些片段；生产需要 rerank、相关性阈值和引用校验。
6. **集合 schema 迁移限制**：真实 Milvus standalone 3.0.8 对旧集合 `add_function_field` 报 `StorageV3` 不可用（`code=1100`），无法原地添加 BM25 sparse 字段；本次仅重建了本项目自己的 `industrial_kb`（8 chunk），用户已有 `manufacturing_materials`/`kb_docs`/`ad_scenarios` 未改动。旧集合保留 dense 降级。
7. **Milvus Lite 分析器差异**：Lite 3.2.2 不认 `chinese`，只支持 `standard`/`jieba`；`standard` 对中文无召回，CI 与 Milvus Lite 使用 `jieba`（`jieba==0.42.1`）。standalone 使用 `chinese`。代码按 URI 自动选择并支持 `--analyzer-type` / `MILVUS_RAG_ANALYZER_TYPE` 覆盖。

## 2. 真实 Milvus 压测基线

命令（独立压测集合，默认结束后清理，不触碰 `industrial_kb`）：

```bash
poetry run milvus-rag benchmark --chunks 2000 --queries 200 --concurrency 8 \
  --top-k 4 --batch-size 128 --collection industrial_kb_bench
```

结果：

| 项目 | 数值 |
| --- | ---: |
| 写入 chunk 数 | 2000 |
| 写入总耗时 | 1.9309 s |
| 其中 embedding 耗时 | 0.0725 s |
| 其中 Milvus upsert 耗时 | 1.8585 s |
| 写入吞吐 | 1035.77 chunks/s |
| 查询次数 / 并发 | 200 / 8 |
| 查询错误数 | 0（error_rate=0） |
| 查询阶段墙钟耗时 | 0.2043 s |
| 查询 QPS | 978.87 |
| 单次查询延迟均值 | 7.92 ms |
| p50 / p95 / p99 / max | 7.27 / 11.78 / 20.26 / 26.0 ms |
| 查询文本 embedding 总耗时 | 0.0062 s |

注：延迟统计只包含 `dense_search`，不包含线上 LLM 生成与 rerank；使用合成文本、占位 embedding、无标量过滤、单机 WSL、2k 规模、Strong 一致性。该结果只能作为脚本可用性与小规模起点，不能作为生产容量证明。

## 3. 本次已落地

- 新增 `data/golden_qa.jsonl` 与 `evaluation.py`，提供 `milvus-rag eval`，输出 recall@k、hit_rate@k、MRR@k、nDCG@k、关键词命中、引用支持精确率、引用覆盖率、误拒答率、不可回答拒答率，支持 JSON 报告。
- 新增 `benchmark.py` 与 `milvus-rag benchmark`，支持独立集合写入 + 并发检索压测，输出写入吞吐与 p50/p95/p99/QPS/错误率，默认拒绝使用 `industrial_kb`。
- CI 在独立 Milvus Lite 数据库上增加 `ingest` + `eval` 步骤。
- 数据生命周期：`MilvusBackend.chunk_ids_for_doc / delete_by_ids` + `Ingestor` 写入新 chunk 后清理同一 `doc_id` 的过期旧 chunk。已在真实 Milvus 上用临时集合验证：长文档 4 chunk 更新为短文档 1 chunk 后，`stale_removed=3`、最终集合仅剩 1 条；临时集合已删除。全量测试 68 项通过。
- 生成与拒答：`ExtractiveGenerator` 增加词重叠拒答门控（默认 0.2）并改为按命中名次先验排序证据句；新增 `OpenAICompatibleGenerator`，通过 stdlib HTTP 调 OpenAI 兼容 `/chat/completions`，system prompt 要求仅依据资料、无证据拒答、逐句 `[n]` 引用；CLI 支持 `--llm-base-url/--llm-model/--llm-api-key/--llm-timeout` 或 `MILVUS_RAG_LLM_*` 环境变量；已通过假 transport 单测，尚未连接真实 LLM endpoint 做端到端与评测。
- 真实 BM25 混合检索：`schema.py` 新增 `sparse_vector`，`MilvusBackend` 建集合时添加 `text` analyzer、Milvus `FunctionType.BM25` 与 `SPARSE_INVERTED_INDEX/BM25` 索引；实现 `lexical_search`（BM25 + 标量过滤 + Strong 一致性）；`hybrid` 现在执行 dense + BM25 双路检索并 RRF 融合。旧 schema 集合自动降级 dense 并给出 `NotImplementedError` 提示。CI 的 `milvus-lite` extra 新增 `jieba==0.42.1`，本地 WSL 与真实 Milvus 验证通过，全量 pytest 通过（含后续新增的 Rerank 与 Embedding 适配层单测）。
- 生产 Embedding 适配层：新增 `http_embedding.py` 与 `OpenAICompatibleEmbedder`（兼容 `/embeddings`，批处理、Bearer 鉴权、超时、429/5xx/传输瞬态指数退避重试、4xx 快速失败、维度/有限值/零向量校验、可选 L2 归一化）；新增 `Embedder` 协议并让 `HybridRetriever`/`Ingestor`/`benchmark` 依赖抽象；CLI/env 支持 `MILVUS_RAG_EMBEDDING_*` 并自动回退 `HashingEmbedder`。假 transport 单测覆盖批处理/排序/归一化/重试/校验/参数配对；尚未连接真实 embedding endpoint，模型版本治理与重建流程未完成，不能算生产 embedding 已闭环。
- Rerank 适配层：新增 `rerank.py`（`Reranker` 协议 + `HTTPReranker`，兼容 `/rerank` 请求格式，默认 fail-open、支持 strict，校验 malformed response），`HybridRetriever` 支持召回后重排，CLI 增加 `--rerank-base-url/--rerank-model/--rerank-api-key/--rerank-timeout/--rerank-strict` 与 `MILVUS_RAG_RERANK_*`；eval 报告记录 `rerank_model`。假 transport 单测覆盖请求、重排、异常回退与参数校验；尚未连接真实 rerank endpoint，不能计入生产质量达标。

## 4. 仍未关闭的 P0 阻断项

- 生产级 embedding 仍只有 `OpenAICompatibleEmbedder` 适配层与假 transport 单测：未连接真实 endpoint，未验证真实模型维度/召回质量，缺模型版本/维度元数据治理与双索引重建流程；当前基线与真实 Milvus 验证仍使用 `HashingEmbedder`。
- 真实 LLM 端到端联调、无证据拒答质量评测与逐句引用校验（当前只有抽取式启发式拒答与假 transport 单测）。
- Rerank 只有 `HTTPReranker` 适配层与假 transport 单测，未连接真实 cross-encoder/托管 rerank 服务，未用真实 golden QA 做 rerank 前后对比；默认不启用。当前 BM25 + dense + RRF 在无过滤场景仍存在跨域噪声导致引用精确率下降（0.8158 vs dense 0.8684），相关性阈值校准、查询改写与同义词词典也未实现。
- 文档版本、内容哈希、原子切换与回滚（已能清理旧 chunk，但尚非原子发布）。
- 租户/文档 ACL、审计日志、限流。
- 结构化日志、指标、链路追踪与告警。
- 10 万～1000 万级容量压测、索引/分区/副本调优、备份恢复演练。