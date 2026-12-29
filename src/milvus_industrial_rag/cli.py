"""Command line interface: ``milvus-rag {demo,search,ask,ingest}``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .backend import InMemoryBackend, VectorBackend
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
DEFAULT_CHUNK_SIZE = 320
DEFAULT_OVERLAP = 64
DEFAULT_TOP_K = 4

DEMO_QUESTIONS = (
    "综采工作面瓦斯浓度达到多少必须撤出人员？",
    "变电站红外测温发现开关柜触头温度超过多少需要停电检修？",
    "风电机组齿轮箱轴承振动速度超过多少会触发预警？",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="milvus-rag",
        description="工业知识库 RAG：Milvus 向量检索演示（内存后端可离线运行）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="使用内存后端跑离线演示，不连接 Milvus")
    demo.add_argument("--mode", choices=VALID_MODES, default="hybrid")
    demo.add_argument("--top-k", type=int, default=3)
    demo.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    demo.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    for name, help_text in (
        ("search", "检索知识库并打印命中片段"),
        ("ask", "检索并生成带引用的回答"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("query")
        command.add_argument("--backend", choices=("memory", "milvus"), default="memory")
        command.add_argument("--data", type=Path, default=None, help="JSONL 文档路径（仅 memory 后端）")
        command.add_argument("--uri", default=DEFAULT_URI)
        command.add_argument("--token", default="")
        command.add_argument("--collection", default=DEFAULT_COLLECTION)
        command.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
        command.add_argument("--domain", default=None, help="按业务域过滤，例如 coal_mine / power_grid")
        command.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        command.add_argument("--mode", choices=VALID_MODES, default="hybrid")
        command.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
        command.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    ingest = subparsers.add_parser("ingest", help="把 JSONL 文档切分、向量化并写入 Milvus 集合")
    ingest.add_argument("data", type=Path)
    ingest.add_argument("--uri", default=DEFAULT_URI)
    ingest.add_argument("--token", default="")
    ingest.add_argument("--collection", default=DEFAULT_COLLECTION)
    ingest.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    ingest.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ingest.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    return parser


def _retrieval_config(mode: str, top_k: int, candidate_floor: int = 12) -> RetrievalConfig:
    return RetrievalConfig(mode=mode, top_k=top_k, candidate_k=max(candidate_floor, top_k))


def _print_hit(index: int, hit: SearchHit) -> None:
    snippet = hit.text if len(hit.text) <= 120 else f"{hit.text[:117]}..."
    print(f"{index}. [{hit.score:.4f}] {hit.title} ({hit.chunk_id}, domain={hit.domain})")
    print(f"   {snippet}")


def _run_demo(args: argparse.Namespace) -> int:
    documents = load_bundled_documents()
    embedder = HashingEmbedder(dim=DEFAULT_EMBED_DIM)
    backend = InMemoryBackend()
    ingestor = Ingestor(backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap)
    report = ingestor.ingest(documents)
    service = RAGService(
        HybridRetriever(backend, embedder, _retrieval_config(args.mode, args.top_k))
    )
    print("离线演示：内存后端（无需 Milvus 服务）")
    print(f"已加载文档 {report.documents} 篇，切分并写入 {report.chunks} 个 chunk。")
    for question in DEMO_QUESTIONS:
        answer = service.answer(question)
        print()
        print(f"问题：{answer.question}")
        print(f"回答：{answer.text}")
        print("引用：" + "；".join(answer.citations))
    return 0


def _run_query(args: argparse.Namespace) -> int:
    embedder = HashingEmbedder(dim=args.embed_dim)
    if args.backend == "milvus":
        if args.data is not None:
            raise ValueError("--data 仅用于 memory 后端；写入 Milvus 请先执行 ingest 子命令")
        backend: VectorBackend = MilvusBackend(
            uri=args.uri,
            collection_name=args.collection,
            embed_dim=args.embed_dim,
            token=args.token or None,
        )
        backend.ensure_ready()
    else:
        documents = load_jsonl(args.data) if args.data else load_bundled_documents()
        memory_backend = InMemoryBackend()
        report = Ingestor(
            memory_backend, embedder, chunk_size=args.chunk_size, overlap=args.overlap
        ).ingest(documents)
        print(
            f"[memory] 已加载 {report.documents} 篇文档 / {report.chunks} 个 chunk",
            file=sys.stderr,
        )
        backend = memory_backend

    service = RAGService(
        HybridRetriever(backend, embedder, _retrieval_config(args.mode, args.top_k))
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
    embedder = HashingEmbedder(dim=args.embed_dim)
    backend = MilvusBackend(
        uri=args.uri,
        collection_name=args.collection,
        embed_dim=args.embed_dim,
        token=args.token or None,
    )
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
    except (ValueError, RuntimeError, FileNotFoundError, NotImplementedError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())