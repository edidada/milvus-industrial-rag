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
# 使用问题自带的 domain 元数据过滤
poetry run milvus-rag eval --top-k 3 --json-report eval-report.json

# 不使用 domain 过滤，测纯向量召回
poetry run milvus-rag eval --top-k 3 --ignore-domain --json-report eval-report-unfiltered.json
```

真实 Milvus 上的结果：

| 指标 | 带 domain 过滤 | 不使用 domain 过滤 |
| --- | ---: | ---: |
| recall@3 | 1.0000 | 1.0000 |
| hit_rate@3 | 1.0000 | 1.0000 |
| MRR@3 | 0.9737 | 0.9737 |
| nDCG@3 | 0.9806 | 0.9806 |
| keyword_exact | 1.0000 | 1.0000 |
| keyword_coverage | 1.0000 | 1.0000 |
| citation_support_precision | 0.9737 | 0.9474 |
| citation_doc_coverage | 1.0000 | 1.0000 |
| false_refusal_rate | 0.0000 | 0.0000 |
| unanswerable_refusal_rate | **1.0000** | **1.0000** |

结果解读（严格口径）：

1. **召回率接近满分主要因为语料只有 8 篇且问题与原文关键词高度重合**，不能外推到生产；生产 golden set 必须来自真实业务问题并覆盖长尾表述、同义改写、多跳与表格。
2. **不可回答问题的拒答率已从 0% 提升到 100%**：`ExtractiveGenerator` 增加了问题-句子词重叠门控（默认 `min_overlap=0.2`），低于阈值直接返回拒答文案。但这只是词汇重叠启发式，不等于生产级无答案识别；仍需真实 LLM grounding、rerank 相关性阈值与独立留出集验证。
3. **引用支持精确率小于 1**：top-3 命中了非期望文档，抽取式生成器仍会引用这些片段；生产需要 rerank、相关性阈值和引用校验。
4. 带过滤与不带过滤在本小语料上差距很小，说明当前占位 embedding 在样例集上可用，但**不能替代真实语义 embedding 评测**。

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
- 生成与拒答：`ExtractiveGenerator` 增加词重叠拒答门控（默认 0.2）；新增 `OpenAICompatibleGenerator`，通过 stdlib HTTP 调 OpenAI 兼容 `/chat/completions`，system prompt 要求仅依据资料、无证据拒答、逐句 `[n]` 引用；CLI 支持 `--llm-base-url/--llm-model/--llm-api-key/--llm-timeout` 或 `MILVUS_RAG_LLM_*` 环境变量；已通过假 transport 单测，尚未连接真实 LLM endpoint 做端到端与评测。

## 4. 仍未关闭的 P0 阻断项

- 生产级 embedding 替换 `HashingEmbedder`，模型版本与重建流程。
- 真实 LLM 端到端联调、无证据拒答质量评测与逐句引用校验（当前只有抽取式启发式拒答与假 transport 单测）。
- 真实 Milvus 混合检索（BM25/稀疏 + dense + RRF）与 Rerank（当前 `hybrid` 退化为 dense）。
- 文档版本、内容哈希、原子切换与回滚（已能清理旧 chunk，但尚非原子发布）。
- 租户/文档 ACL、审计日志、限流。
- 结构化日志、指标、链路追踪与告警。
- 10 万～1000 万级容量压测、索引/分区/副本调优、备份恢复演练。