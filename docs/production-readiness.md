# milvus-industrial-rag 生产环境严格对标评估

- 评估日期：2026-12-30
- 对标基线：commit `71fef79`（main 分支）
- 评估口径：以“可上线、可回归、可运维、可审计”的生产级企业 RAG 为目标，不按演示/POC 标准放宽。
- 结论：**当前不具备生产上线条件，仅达到 POC/技术验证级；加权得分 23.5/100。**

## 1. 总评

| 维度 | 权重 | 得分（5 分制） | 现状判断 |
| --- | ---: | ---: | --- |
| A. 检索质量与评测闭环 | 20% | 1.0 | 无 golden set、无 recall/faithfulness 指标，真实 Milvus 实际只有 dense 检索 |
| B. Embedding 与索引 | 15% | 1.0 | `HashingEmbedder` 为离线占位；`AUTOINDEX` 默认参数；无模型版本治理 |
| C. 文档治理与切块 | 10% | 1.5 | 段落+固定滑窗切块，不识别章节/条款/表格，`chunk_id=doc_id#seq` 不稳定 |
| D. 生成与引用溯源 | 15% | 1.0 | 仅抽取式 `ExtractiveGenerator`，无真实 LLM、无句子级引用校验 |
| E. 数据生命周期与一致性 | 10% | 1.0 | 只 upsert 不删旧 chunk；无 doc 版本、内容哈希、回滚能力 |
| F. 性能容量与可扩展性 | 10% | 1.0 | 无压测、无容量规划、无分区/副本策略；默认 Strong 一致性未评估代价 |
| G. 可靠性与容灾 | 5% | 1.0 | 无重试/超时/熔断/健康检查/备份恢复演练 |
| H. 安全合规与权限 | 10% | 1.5 | 已做凭据外置与过滤白名单，但无租户/文档 ACL、审计与限流 |
| I. 可观测性与运维 | 5% | 0.0 | 无结构化日志、指标、链路追踪与告警 |
| J. 工程化与发布 | 5% | 2.5 | pytest 全量（含 Milvus Lite 真实引擎与适配层单测）+ CI + Poetry 打包；缺锁文件、静态检查、覆盖率门禁、standalone E2E |
| **加权总分** | **100%** | **1.18 / 5** | **23.5 / 100（POC 级）** |

等级定义：0–30 POC；30–60 试点；60–80 有条件生产；≥80 生产级；≥90 行业严格对标级。

## 2. 逐项证据与差距

### A. 检索质量与评测闭环（P0）

现状证据（阶段 0/1 部分已推进，评分未上调）：
- 已落地 golden QA 23 条、`milvus-rag eval`、`milvus-rag benchmark` 与 CI 评测步骤；真实 Milvus 基线见 `phase0-baseline.md`。
- 已打通真实 Milvus 3.0.8 的 BM25 稀疏检索：新集合 schema 含 `text` analyzer、`FunctionType.BM25` 与 `sparse_vector`（`SPARSE_INVERTED_INDEX`/BM25），`lexical` 与 `hybrid`（dense + BM25 + RRF）不再退化；旧 schema 集合自动降级 dense。
- 已新增 `Reranker` 协议与 `HTTPReranker` 适配层（Cohere/Jina/vLLM `/rerank` 兼容，fail-open 默认、strict 可选，malformed response 校验），`HybridRetriever` 支持候选集重排，CLI/eval 已接入；仅有假 transport 单测，尚未用真实 rerank endpoint 与 golden QA 验证。
- 仍缺：真实 cross-encoder/托管 Rerank 联调与相关性阈值校准；无过滤场景下 BM25 跨域噪声使 hybrid 引用精确率低于 dense（0.8158 vs 0.8684）；无查询改写、同义词/缩略语词典、多轮指代消解；golden set 仅 23 条且语料仅 8 篇，不能代表生产分布。
- 8 篇示例文档与 3 个 demo 问题只能验证链路连通，不能代表生产分布。

生产要求：
- 建立覆盖各业务域、问题类型（事实型、条款型、多跳、表格、无答案、越权）的 golden set；上线后持续回流真实问题。
- 每次提交运行检索与回答回归，指标不达标阻断发布。
- 真实 lexical/BM25（Milvus 原生能力或独立搜索引擎）+ dense 混合 + RRF，再接入 cross-encoder/托管 rerank。
- 查询改写、同义词/缩略语词典、多轮指代消解。

### B. Embedding 与索引（P0）

现状证据：
- 已新增 `OpenAICompatibleEmbedder` 适配层（OpenAI 兼容 `/embeddings`、批处理、429/5xx/传输重试退避、4xx 快速失败、维度/有限值/零向量校验、可选归一化）与 `Embedder` 协议，CLI 支持 `MILVUS_RAG_EMBEDDING_*` 配置；已有假 transport 单测，尚未连接真实模型 endpoint。
- `embedding.py` 中 `HashingEmbedder` 是特征哈希词袋，维度 256，仍为默认/CI 占位实现，无法处理语义同义、跨表述召回。
- `schema.py` 无 `embedding_model`、`embedding_version`、`content_hash` 字段；模型升级后无法判断哪些向量需要重建。
- `milvus_backend.py` 仅创建 `AUTOINDEX + COSINE`，未根据数据规模选择 HNSW/IVF/DiskANN、未做参数调优与召回率验证。

生产要求：
- 替换为生产级中文/多语 embedding（如 BGE-M3 或合规托管 API），固定模型版本与维度，记录在 collection/schema 元数据中。
- 向量化管道支持批量、限流、重试、失败断点续跑与离线重建；embedding 升级采用双索引/蓝绿切换。
- 按数据量与延迟目标做索引选型与参数基准测试。

### C. 文档治理与切块（P1）

现状证据：
- `chunking.py` 只按空行分段 + 字符数滑窗，不识别标题层级、条款编号、表格、审批流。
- `chunk_id = doc_id#seq` 在文档前面插入一段后，后续所有 chunk 的 ID 整体漂移，无法稳定溯源和增量更新。
- 元数据只有 `doc_id/title/source/domain/seq`，没有部门、密级、生效日期、文档版本、父级标题、chunk 类型等。

生产要求：
- 结构感知切块：按章节/条款/表格/流程节点切分；表格保持行列结构或转为结构化事实表。
- 稳定锚点：`chunk_id` 由文档 ID + 结构路径/内容哈希生成，不依赖序号。
- 结构化事实（指标、实体、事件）使用代理键与一致性维度建模，通过业务实体 ID 与文档 chunk 关联。

### D. 生成与引用溯源（P0）

现状证据：
- `rag.py` 默认 `ExtractiveGenerator`，只是抽取句子拼接，不是大模型生成。
- 引用只是命中的文档列表，不验证回答中每句结论是否有对应证据支持，无拒答阈值与冲突处理。

生产要求：
- 接入真实 LLM，使用严格 grounding prompt，要求逐句引用；无足够证据时明确拒答。
- 生成后做 citation entailment/一致性校验；多文档冲突时给出冲突说明而非强行合并。
- 控制上下文 token、延迟与成本，记录模型版本与 prompt 版本。

### E. 数据生命周期与一致性（P0）

现状证据：
- `ingest.py` 仅 `upsert`；README 已注明：同一文档 chunk 数量减少时旧 chunk 不会被删除，会形成脏数据。
- 无文档版本、删除/下架、重建、回滚、软删除与 TTL 机制。
- 默认 `Strong` 一致性保证写后立即可查，但未评估其对吞吐和延迟的影响；生产检索是否需要 Strong 应显式配置。

生产要求：
- 以 `doc_id + doc_version + content_hash` 管理版本；新版本写入成功后原子切换，清理旧 chunk。
- 支持单文档删除、批量重建、回滚与死信重试；对账任务校验 doc 数与 chunk 数。
- 明确一致性级别：写后验证使用 Strong 或显式 flush，线上检索按 SLA 选择。

### F. 性能容量与可扩展性（P0/P1）

现状证据：无任何 QPS、p95/p99、索引构建时间、内存/磁盘占用、召回率随规模变化的数据。

生产要求：
- 按目标规模（如 10 万 / 100 万 / 1000 万 chunk）压测写入、检索、并发与过滤选择性。
- 输出 p50/p95/p99、QPS、错误率、资源水位与成本模型；确定 Milvus standalone 还是 cluster、副本数、分区键（租户/业务域/时间）。
- 为 `doc_id/domain/source` 等高频过滤字段建立标量索引并验证过滤查询性能。

### G. 可靠性与容灾（P1）

现状证据：`MilvusClient` 调用无 timeout、重试、熔断；无健康检查；无备份恢复方案与演练记录。

生产要求：
- 连接超时、重试退避、熔断与降级；启动/存活探针。
- Milvus 元数据与对象存储备份策略，定期恢复演练，明确 RTO/RPO。
- 依赖故障时的用户可见降级策略（例如仅返回检索片段并标注降级）。

### H. 安全合规与权限（P0）

现状证据：
- 已有：凭据未入库、支持用户名密码/Token/TLS 地址、过滤字段白名单、过滤值转义。
- 缺失：租户/组织/部门/文档 ACL 字段与强制过滤；无审计日志（谁在何时查了什么、返回了哪些文档）；无限流；无 TLS 证书校验配置；无 PII/密级标注与脱敏。

生产要求：
- 权限校验在服务端强制注入过滤条件，禁止仅依赖前端或 LLM；针对越权用例做自动化测试。
- 审计日志覆盖查询、检索命中、回答、管理操作；敏感操作可追溯。
- API 限流、超时、请求大小限制；密钥托管；按密级做字段/文档脱敏。

### I. 可观测性与运维（P1）

现状证据：仅 CLI `print`，无结构化日志、指标、trace、告警。

生产要求：
- 每次请求携带 `request_id`，记录 query 改写耗时、embedding 耗时、Milvus 检索耗时、rerank 耗时、LLM 耗时、token 消耗、命中 chunk、拒答原因。
- Prometheus 指标与 Grafana 面板；错误率、延迟、空召回率、LLM 失败率告警。
- 建立 runbook：索引重建、文档回滚、依赖故障、容量告警处理流程。

### J. 工程化与发布（P1）

现状证据：
- 正向：Poetry PEP 621 打包、wheel/sdist 构建、pytest 全量通过、GitHub Actions、Milvus Lite 真实引擎测试、CLI demo。
- 缺口：无 `poetry.lock`；无 ruff/mypy 等静态检查；无覆盖率门禁；无 standalone Milvus 集成测试与 nightly 压测；无依赖安全扫描；无版本发布/变更记录规范。

生产要求：
- 提交 lock 文件并固定 CI 依赖；引入 lint/type/coverage 门禁。
- nightly 跑 standalone Milvus（开启鉴权）+ 备份恢复 + 性能基线；关键变更执行发布评审。

## 3. 上线前必须关闭的 P0 阻断项

1. 生产级 embedding 替换 `HashingEmbedder`（适配层已实现，真实 endpoint 联调、模型/维度/版本治理与重建流程未完成）。
2. 建立 golden QA 评测集与 CI 质量门禁：recall@k、nDCG、answer correctness、citation precision、faithfulness、拒答率。
3. 接入真实 LLM 生成与逐句引用校验；无证据拒答；冲突处理。
4. 打通真实 Milvus 的 BM25/稀疏 + 稠密混合检索（已完成，旧 schema 需重建）与真实 Rerank 联调（适配层已实现，真实 endpoint 与 golden QA 前后对比未完成，缺少相关性阈值校准）。
5. 文档生命周期：版本、内容哈希、旧 chunk 清理、重建与回滚。
6. 租户/部门/文档级 ACL 强制过滤 + 审计日志 + 越权泄露零通过测试。
7. 性能与容量压测报告：明确索引、一致性级别、分区/副本方案与 p95/p99、QPS 达标证据。
8. 可观测性最小集：请求追踪、分阶段耗时、空召回/错误/LLM 失败指标与告警。
9. 备份恢复演练与故障降级方案。

## 4. 生产验收门槛（建议写入发布门禁）

以下为默认目标值，须在立项时结合业务 SLA 确认：

| 类别 | 指标 | 门禁 |
| --- | --- | --- |
| 检索 | recall@10（工业域 golden set） | ≥ 0.90 |
| 检索 | nDCG@10 / MRR@10 | ≥ 0.80 / ≥ 0.85 |
| 检索 | 多跳/跨文档专项 recall@10 | ≥ 0.80 |
| 生成 | 回答正确率（人工或校准后的 LLM judge） | ≥ 0.85 |
| 生成 | 引用支持精确率（引用片段能支撑对应结论） | ≥ 0.95 |
| 生成 | 忠实度 groundedness | ≥ 0.95 |
| 生成 | 无答案问题正确拒答率 | ≥ 0.95 |
| 生成 | 严重幻觉率（无依据事实断言） | ≤ 2% |
| 性能 | 检索（不含 LLM）p95 / p99 | ≤ 200ms / ≤ 500ms（按容量基线确认） |
| 性能 | 目标并发下错误率 | ≤ 0.1% |
| 数据 | 增量更新后残留旧 chunk | 0 |
| 安全 | 越权检索/回答泄露用例 | 0 通过 |
| 运维 | 备份恢复演练 RTO/RPO | 满足业务 SLA 且演练通过 |
| 工程 | CI 门禁（测试/评测/lint/type） | 全部通过 |

## 5. 分阶段整改路线

> 阶段 0 已落地：golden QA 评测、`milvus-rag eval`、`milvus-rag benchmark`、CI 评测步骤与真实 Milvus 基线记录见 [`phase0-baseline.md`](phase0-baseline.md)。当前总分仍为 POC 级，P0 阻断项尚未关闭。

### 阶段 0：建立可量化基线（先做，避免“拍脑袋 90%”）
- 从真实业务问题构建 golden set（建议首批 ≥200 条，分域分层，标注标准答案与证据 chunk）。
- 新增评测脚本与结果报告：dense 当前基线、per-domain 指标、失败案例分析。
- 新增 standalone Milvus 集成测试脚本与基础压测脚本。

退出标准：能给出当前版本的 recall@10、引用准确率、拒答率与 p95 延迟基线，并纳入 CI 报告。

> 2026-12-30 进展：已完成工具链与 23 条示例好题基线（19 可回答 + 4 不可回答），真实 Milvus 2k chunk 压测跑通；生产 golden set 规模与 10 万+ 容量压测仍待补。

### 阶段 1：补齐生产主干
- 替换生产 embedding；接入真实 LLM 与逐句引用；旧 chunk 清理与版本化。
- 权限字段与强制过滤、审计日志、结构化日志与最小指标。
- 锁文件、静态检查、覆盖率与 E2E 门禁。

退出标准：P0 阻断项 1–9 关闭，评测门禁达标，可进入受控试点。

### 阶段 2：结构感知与检索增强
- 结构感知切块（章节/条款/表格/流程），稳定锚点与父子块。
- 真实 BM25/稀疏 + dense + RRF + rerank；查询改写与同义词典。
- 结构化事实表（代理键 + 维度）与文档 chunk 关联，按问题类型路由。

退出标准：多跳/条款/表格专项指标达标，失败样本可归因到检索、切块或生成环节。

### 阶段 3：规模化与持续运营
- 大规模压测与索引/分区/副本调优；成本模型。
- 备份恢复演练、故障演练、灰度发布与回滚。
- 评测集持续回流与版本化，模型/prompt/索引变更全量回归。

退出标准：通过生产验收门槛并完成上线评审。

## 6. 2026-12-30 阶段 1 部分进展

- 数据生命周期部分：`Ingestor` 已实现写入新 chunk 后按 `doc_id` 删除过期旧 chunk，真实 Milvus 临时集合验证通过（4 chunk → 1 chunk，清理 3 条）；文档版本/内容哈希/原子切换/回滚仍待补。
- 拒答兜底：`ExtractiveGenerator` 增加问题-句子词重叠门控（默认 0.2），真实 Milvus golden QA 的不可回答拒答率由 0% 升至 100%；该门控是启发式，不替代生产 LLM grounding。
- LLM 接入骨架：新增 `OpenAICompatibleGenerator`（OpenAI 兼容 `/chat/completions`、grounding prompt、无证据拒答约束、引用编号要求）及 CLI/env 配置；假 transport 单测通过，尚未用真实 LLM endpoint 联调/评测。
- 真实 BM25 混合检索：`MilvusBackend` 新建集合带 `FunctionType.BM25` + `SPARSE_FLOAT_VECTOR`，`lexical_search` 与 RRF `hybrid` 在真实 Milvus 3.0.8 跑通；真实评测带过滤 hybrid 与 dense 持平（citation 0.9737），无过滤 hybrid citation 0.8158 低于 dense 0.8684，暴露 BM25 跨域噪声与缺 Rerank 问题；抽取式生成器改为名次先验排序以消除 RRF 分数量级差异。全量 pytest 在 CI 与 Milvus Lite 通过，真实 Milvus standalone 由 WSL 运维验证。
- Rerank 适配层：新增 `HTTPReranker`（`/rerank` 请求与响应解析、fail-open/strict 策略）并接入 `HybridRetriever` 与 CLI/eval；假 transport 单测通过，尚未接入真实 rerank 服务，当前整体仍不满足生产级重排验收。
- Embedding 适配层：新增 `OpenAICompatibleEmbedder`（`/embeddings`、批处理、重试退避、响应校验）并接入全部 CLI 命令与 `Embedder` 协议；假 transport 单测通过，尚未用真实模型 endpoint 做召回评测，模型版本治理/重建/双索引未实现。
- 以上进展不改变本报告总评分：生产 embedding 真实联调与版本治理、真实 Rerank 联调、ACL/审计、可观测性、规模化压测等 P0 仍未关闭。