"""Command line interface: ``milvus-rag {demo,search,ask,ingest,eval,benchmark}``.

Every command talks to a real Milvus deployment (standalone server or Milvus
Lite file database). Connection settings can be passed as flags or through
``MILVUS_RAG_URI`` / ``MILVUS_RAG_USER`` / ``MILVUS_RAG_PASSWORD`` /
``MILVUS_RAG_DATABASE`` / ``MILVUS_RAG_TOKEN`` environment variables.

The ``MILVUS_RAG_*`` prefix is intentional: pymilvus itself reads
``MILVUS_URI`` at import time and rejects local Milvus Lite file paths there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .benchmark import BenchmarkConfig, run_benchmark
from .dataset import load_bundled_documents, load_jsonl
from .embedding import Embedder, HashingEmbedder
from .http_embedding import OpenAICompatibleEmbedder
from .evaluation import (
    evaluate_questions,
    load_bundled_golden_questions,
    load_golden_questions,
)
from .ingest import Ingestor
from .milvus_backend import MilvusBackend
from .models import SearchHit
from .rag import OpenAICompatibleGenerator, RAGService
from .rerank import HTTPReranker
from .retrieval import VALID_MODES, HybridRetriever, RetrievalConfig

DEFAULT_EMBED_DIM = 256
DEFAULT_COLLECTION = "industrial_kb"
DEFAULT_URI = "http://localhost:19530"
DEFAULT_DATABASE = "default"
DEFAULT_CHUNK_SIZE = 320
DEFAULT_OVERLAP = 64
DEFAULT_TOP_K = 4

DEMO_QUESTIONS = (
    "综采工作面瓦斯浓度达到多少必须撤出人员？",
    "变电站红外测温发现开关柜触头温度超过多少需要停电检修？",
    "风电机组齿轮箱轴承振动速度超过多少会触发预警？",
)


def _env(name: str, fallback: str = "") -> str:
    return os.environ.get(name, fallback)


def _add_milvus_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--uri", default=_env("MILVUS_RAG_URI", DEFAULT_URI), help="Milvus 地址，默认读取 MILVUS_RAG_URI")
    parser.add_argument("--user", default=_env("MILVUS_RAG_USER"), help="Milvus 用户名，默认读取 MILVUS_RAG_USER")
    parser.add_argument(
        "--password",
        default=_env("MILVUS_RAG_PASSWORD"),
        help="Milvus 密码，默认读取 MILVUS_RAG_PASSWORD（推荐用环境变量，避免进入 shell 历史）",
    )
    parser.add_argument("--database", default=_env("MILVUS_RAG_DATABASE", DEFAULT_DATABASE), help="Milvus 数据库名")
    parser.add_argument("--token", default=_env("MILVUS_RAG_TOKEN"), help="Milvus API token（与用户名密码二选一）")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="集合名称")
    parser.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM, help="向量维度")
    parser.add_argument(
        "--analyzer-type",
        default=_env("MILVUS_RAG_ANALYZER_TYPE") or None,
        help="BM25 文本分析器类型；默认 standalone 用 chinese、Milvus Lite 用 jieba",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=_env("MILVUS_RAG_EMBEDDING_BASE_URL"),
        help="OpenAI 兼容 Embedding API 基地址，默认读取 MILVUS_RAG_EMBEDDING_BASE_URL",
    )
    parser.add_argument(
        "--embedding-model",
        default=_env("MILVUS_RAG_EMBEDDING_MODEL"),
        help="Embedding 模型名，默认读取 MILVUS_RAG_EMBEDDING_MODEL",
    )
    parser.add_argument(
        "--embedding-api-key",
        default=_env("MILVUS_RAG_EMBEDDING_API_KEY"),
        help="Embedding API Key，推荐使用环境变量 MILVUS_RAG_EMBEDDING_API_KEY",
    )
    parser.add_argument("--embedding-timeout", type=float, default=30.0, help="Embedding 请求超时秒数")
    parser.add_argument("--embedding-batch-size", type=int, default=64, help="Embedding 批大小")
    parser.add_argument("--embedding-retries", type=int, default=2, help="Embedding 瞬态错误重试次数")


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-base-url",
        default=_env("MILVUS_RAG_LLM_BASE_URL"),
        help="OpenAI 兼容 API 基地址（如 https://host/v1），默认读取 MILVUS_RAG_LLM_BASE_URL",
    )
    parser.add_argument(
        "--llm-model",
        default=_env("MILVUS_RAG_LLM_MODEL"),
        help="LLM 模型名，默认读取 MILVUS_RAG_LLM_MODEL",
    )
    parser.add_argument(
        "--llm-api-key",
        default=_env("MILVUS_RAG_LLM_API_KEY"),
        help="LLM API Key，推荐使用环境变量 MILVUS_RAG_LLM_API_KEY",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=30.0,
        help="LLM 请求超时秒数",
    )


def _make_embedder(args: argparse.Namespace) -> Embedder:
    base_url = (getattr(args, "embedding_base_url", "") or "").strip()
    model = (getattr(args, "embedding_model", "") or "").strip()
    if not base_url and not model:
        return HashingEmbedder(dim=args.embed_dim)
    if not base_url or not model:
        raise ValueError("--embedding-base-url and --embedding-model must be provided together")
    return OpenAICompatibleEmbedder(
        base_url=base_url,
        model=model,
        dim=args.embed_dim,
        api_key=getattr(args, "embedding_api_key", "") or None,
        timeout=getattr(args, "embedding_timeout", 30.0),
        batch_size=getattr(args, "embedding_batch_size", 64),
        max_retries=getattr(args, "embedding_retries", 2),
    )


def _add_rerank_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rerank-base-url",
        default=_env("MILVUS_RAG_RERANK_BASE_URL"),
        help="Rerank API 基地址（如 https://host/v1），默认读取 MILVUS_RAG_RERANK_BASE_URL",
    )
    parser.add_argument(
        "--rerank-model",
        default=_env("MILVUS_RAG_RERANK_MODEL"),
        help="Rerank 模型名，默认读取 MILVUS_RAG_RERANK_MODEL",
    )
    parser.add_argument(
        "--rerank-api-key",
        default=_env("MILVUS_RAG_RERANK_API_KEY"),
        help="Rerank API Key，推荐使用环境变量 MILVUS_RAG_RERANK_API_KEY",
    )
    parser.add_argument(
        "--rerank-timeout",
        type=float,
        default=15.0,
        help="Rerank 请求超时秒数",
    )
    parser.add_argument(
        "--rerank-strict",
        action="store_true",
        help="Rerank 失败时直接报错；默认 fail-open 回退到检索顺序",
    )


def _make_reranker(args: argparse.Namespace) -> HTTPReranker | None:
    base_url = (getattr(args, "rerank_base_url", "") or "").strip()
    model = (getattr(args, "rerank_model", "") or "").strip()
    if not base_url and not model:
        return None
    if not base_url or not model:
        raise ValueError("--rerank-base-url and --rerank-model must be provided together")
    return HTTPReranker(
        base_url=base_url,
        model=model,
        api_key=getattr(args, "rerank_api_key", "") or None,
        timeout=getattr(args, "rerank_timeout", 15.0),
        fail_open=not getattr(args, "rerank_strict", False),
    )


def _make_generator(args: argparse.Namespace) -> OpenAICompatibleGenerator | None:
    base_url = (getattr(args, "llm_base_url", "") or "").strip()
    model = (getattr(args, "llm_model", "") or "").strip()
    if not base_url and not model:
        return None
    if not base_url or not model:
        raise ValueError("--llm-base-url and --llm-model must be provided together")
    return OpenAICompatibleGenerator(
        base_url=base_url,
        model=model,
        api_key=getattr(args, "llm_api_key", "") or None,
        timeout=getattr(args, "llm_timeout", 30.0),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="milvus-rag",
        description="工业知识库 RAG：基于 Milvus 向量检索（不走内存后端）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="向 Milvus 写入内置示例文档并运行问答演示")
    _add_milvus_args(demo)
    _add_llm_args(demo)
    _add_rerank_args(demo)
    demo.add_argument("--mode", choices=VALID_MODES, default="hybrid")
    demo.add_argument("--top-k", type=int, default=3)
    demo.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    demo.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    for name, help_text in (
        ("search", "在 Milvus 知识库中检索并打印命中片段"),
        ("ask", "在 Milvus 知识库中检索并生成带引用的回答"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("query")
        _add_milvus_args(command)
        if name == "ask":
            _add_llm_args(command)
        _add_rerank_args(command)
        command.add_argument("--domain", default=None, help="按业务域过滤，例如 coal_mine / power_grid")
        command.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        command.add_argument("--mode", choices=VALID_MODES, default="hybrid")

    ingest = subparsers.add_parser("ingest", help="把 JSONL 文档切分、向量化并写入 Milvus 集合")
    ingest.add_argument("data", type=Path)
    _add_milvus_args(ingest)
    ingest.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ingest.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    eval_parser = subparsers.add_parser("eval", help="用 golden QA 集评测检索与回答质量")
    eval_parser.add_argument("--dataset", type=Path, default=None, help="golden QA JSONL 路径，默认使用内置集")
    _add_milvus_args(eval_parser)
    _add_llm_args(eval_parser)
    _add_rerank_args(eval_parser)
    eval_parser.add_argument("--mode", choices=VALID_MODES, default="hybrid")
    eval_parser.add_argument("--top-k", type=int, default=3)
    eval_parser.add_argument("--json-report", type=Path, default=None, help="保存完整 JSON 报告的路径")
    eval_parser.add_argument("--ignore-domain", action="store_true", help="评测时不使用问题自带的 domain 过滤")

    bench = subparsers.add_parser("benchmark", help="对独立压测集合执行写入与并发检索基准")
    _add_milvus_args(bench)
    bench.set_defaults(collection="industrial_kb_bench")
    bench.add_argument("--chunks", type=int, default=1000)
    bench.add_argument("--queries", type=int, default=100)
    bench.add_argument("--concurrency", type=int, default=8)
    bench.add_argument("--top-k", type=int, default=4)
    bench.add_argument("--batch-size", type=int, default=128)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--domain-filter", action="store_true", help="每次查询按业务域过滤")
    bench.add_argument("--no-cleanup", action="store_true", help="结束后保留压测集合")

    return parser


def _retrieval_config(mode: str, top_k: int, candidate_floor: int = 12) -> RetrievalConfig:
    return RetrievalConfig(mode=mode, top_k=top_k, candidate_k=max(candidate_floor, top_k))


def _print_hit(index: int, hit: SearchHit) -> None:
    snippet = hit.text if len(hit.text) <= 120 else f"{hit.text[:117]}..."
    print(f"{index}. [{hit.score:.4f}] {hit.title} ({hit.chunk_id}, domain={hit.domain})")
    print(f"   {snippet}")


def _make_backend(args: argparse.Namespace) -> MilvusBackend:
    return MilvusBackend(
        uri=args.uri,
        collection_name=args.collection,
        embed_dim=args.embed_dim,
        token=args.token or None,
        username=args.user or None,
        password=args.password or None,
        database=args.database,
        analyzer_type=getattr(args, "analyzer_type", None),
    )


def _run_demo(args: argparse.Namespace) -> int:
    config = _retrieval_config(args.mode, args.top_k)
    reranker = _make_reranker(args)
    documents = load_bundled_documents()
    embedder = _make_embedder(args)
    backend = _make_backend(args)
    report = Ingestor(backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap).ingest(
        documents
    )
    service = RAGService(
        HybridRetriever(backend, embedder, config, reranker=reranker),
        generator=_make_generator(args),
    )
    print("Milvus 后端演示（真实连接 Milvus，不走内存后端）")
    print(f"目标：{args.uri} / database={args.database} / collection={args.collection}")
    print(
        f"已加载文档 {report.documents} 篇，切分并写入 {report.chunks} 个 chunk"
        f"（清理过期 chunk {report.stale_chunks_removed} 个）。"
    )
    for question in DEMO_QUESTIONS:
        answer = service.answer(question)
        print()
        print(f"问题：{answer.question}")
        print(f"回答：{answer.text}")
        print("引用：" + "；".join(answer.citations))
    return 0


def _run_query(args: argparse.Namespace) -> int:
    config = _retrieval_config(args.mode, args.top_k)
    reranker = _make_reranker(args)
    embedder = _make_embedder(args)
    backend = _make_backend(args)
    backend.ensure_ready()
    service = RAGService(
        HybridRetriever(backend, embedder, config, reranker=reranker),
        generator=_make_generator(args) if args.command == "ask" else None,
    )
    filters = {"domain": args.domain} if args.domain else None
    if args.command == "search":
        hits = service.retriever.retrieve(args.query, filters=filters)
        print(f"检索到 {len(hits)} 条结果（mode={args.mode}）：")
        for index, hit in enumerate(hits, start=1):
            _print_hit(index, hit)
        return 0

    answer = service.answer(args.query, filters=filters)
    print(f"问题：{answer.question}")
    print(f"回答：{answer.text}")
    if answer.citations:
        print("引用：")
        for citation in answer.citations:
            print(f"- {citation}")
    return 0


def _run_ingest(args: argparse.Namespace) -> int:
    documents = load_jsonl(args.data)
    embedder = _make_embedder(args)
    backend = _make_backend(args)
    report = Ingestor(backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap).ingest(
        documents
    )
    print(
        f"已写入 Milvus collection {args.collection}：文档 {report.documents} 篇，"
        f"chunk {report.chunks} 个，清理过期 chunk {report.stale_chunks_removed} 个。"
    )
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    config = _retrieval_config(args.mode, args.top_k)
    reranker = _make_reranker(args)
    questions = (
        load_golden_questions(args.dataset)
        if args.dataset
        else load_bundled_golden_questions()
    )
    embedder = _make_embedder(args)
    backend = _make_backend(args)
    backend.ensure_ready()
    service = RAGService(
        HybridRetriever(backend, embedder, config, reranker=reranker),
        generator=_make_generator(args),
    )
    report = evaluate_questions(
        service,
        questions,
        top_k=args.top_k,
        mode=args.mode,
        apply_domain_filter=not args.ignore_domain,
        rerank_model=reranker.model if reranker else None,
    )
    summary = report.summary
    retrieval = summary["retrieval"]
    answer = summary["answer"]
    abstention = summary["abstention"]
    print(
        f"评测问题 {summary['total']} 条（可回答 {summary['answerable']} / "
        f"不可回答 {summary['unanswerable']}），top_k={args.top_k}，mode={args.mode}，"
        f"domain_filter={not args.ignore_domain}，rerank={args.rerank_model or 'off'}"
    )
    print(
        f"检索：recall@{args.top_k}={retrieval['recall_at_k']:.4f} "
        f"hit_rate@{args.top_k}={retrieval['hit_rate_at_k']:.4f} "
        f"MRR@{args.top_k}={retrieval['mrr_at_k']:.4f} "
        f"nDCG@{args.top_k}={retrieval['ndcg_at_k']:.4f}"
    )
    print(
        f"回答：keyword_exact={answer['keyword_exact_match']:.4f} "
        f"keyword_coverage={answer['keyword_coverage']:.4f} "
        f"citation_precision={answer['citation_support_precision']:.4f} "
        f"citation_coverage={answer['citation_doc_coverage']:.4f} "
        f"false_refusal={answer['false_refusal_rate']:.4f}"
    )
    print(
        f"拒答：unanswerable_refusal_rate={abstention['unanswerable_refusal_rate']:.4f} "
        f"({abstention['unanswerable_total']} 条不可回答问题)"
    )
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON 报告已写入 {args.json_report}")
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    config = BenchmarkConfig(
        chunks=args.chunks,
        queries=args.queries,
        concurrency=args.concurrency,
        top_k=args.top_k,
        batch_size=args.batch_size,
        seed=args.seed,
        domain_filter=args.domain_filter,
    )
    backend = _make_backend(args)
    embedder = _make_embedder(args)
    result = run_benchmark(backend, embedder, config, cleanup=not args.no_cleanup)
    print(f"压测集合：{args.collection}（目标 {args.uri} / database={args.database}）")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _run_demo(args)
        if args.command == "ingest":
            return _run_ingest(args)
        if args.command == "eval":
            return _run_eval(args)
        if args.command == "benchmark":
            return _run_benchmark(args)
        return _run_query(args)
    except Exception as exc:  # noqa: BLE001 - CLI turns backend errors into exit code 2
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())