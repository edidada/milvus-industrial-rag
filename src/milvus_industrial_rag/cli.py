"""Command line interface: ``milvus-rag {demo,search,ask,ingest}``.

Every command talks to a real Milvus deployment (standalone server or Milvus
Lite file database). Connection settings can be passed as flags or through
``MILVUS_RAG_URI`` / ``MILVUS_RAG_USER`` / ``MILVUS_RAG_PASSWORD`` /
``MILVUS_RAG_DATABASE`` / ``MILVUS_RAG_TOKEN`` environment variables.

The ``MILVUS_RAG_*`` prefix is intentional: pymilvus itself reads
``MILVUS_URI`` at import time and rejects local Milvus Lite file paths there.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .dataset import load_bundled_documents, load_jsonl
from .embedding import HashingEmbedder
from .ingest import Ingestor
from .milvus_backend import MilvusBackend
from .models import SearchHit
from .rag import RAGService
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="milvus-rag",
        description="工业知识库 RAG：基于 Milvus 向量检索（不走内存后端）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="向 Milvus 写入内置示例文档并运行问答演示")
    _add_milvus_args(demo)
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
        command.add_argument("--domain", default=None, help="按业务域过滤，例如 coal_mine / power_grid")
        command.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        command.add_argument("--mode", choices=VALID_MODES, default="hybrid")

    ingest = subparsers.add_parser("ingest", help="把 JSONL 文档切分、向量化并写入 Milvus 集合")
    ingest.add_argument("data", type=Path)
    _add_milvus_args(ingest)
    ingest.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ingest.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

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
    )


def _run_demo(args: argparse.Namespace) -> int:
    config = _retrieval_config(args.mode, args.top_k)
    documents = load_bundled_documents()
    embedder = HashingEmbedder(dim=args.embed_dim)
    backend = _make_backend(args)
    report = Ingestor(backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap).ingest(
        documents
    )
    service = RAGService(HybridRetriever(backend, embedder, config))
    print("Milvus 后端演示（真实连接 Milvus，不走内存后端）")
    print(f"目标：{args.uri} / database={args.database} / collection={args.collection}")
    print(f"已加载文档 {report.documents} 篇，切分并写入 {report.chunks} 个 chunk。")
    for question in DEMO_QUESTIONS:
        answer = service.answer(question)
        print()
        print(f"问题：{answer.question}")
        print(f"回答：{answer.text}")
        print("引用：" + "；".join(answer.citations))
    return 0


def _run_query(args: argparse.Namespace) -> int:
    config = _retrieval_config(args.mode, args.top_k)
    embedder = HashingEmbedder(dim=args.embed_dim)
    backend = _make_backend(args)
    backend.ensure_ready()
    service = RAGService(HybridRetriever(backend, embedder, config))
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
    embedder = HashingEmbedder(dim=args.embed_dim)
    backend = _make_backend(args)
    report = Ingestor(backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap).ingest(
        documents
    )
    print(
        f"已写入 Milvus collection {args.collection}：文档 {report.documents} 篇，"
        f"chunk {report.chunks} 个。"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _run_demo(args)
        if args.command == "ingest":
            return _run_ingest(args)
        return _run_query(args)
    except Exception as exc:  # noqa: BLE001 - CLI turns backend errors into exit code 2
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())