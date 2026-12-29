from __future__ import annotations

import pytest

from milvus_industrial_rag.embedding import HashingEmbedder
from milvus_industrial_rag.ingest import Ingestor
from milvus_industrial_rag.milvus_backend import MilvusBackend
from milvus_industrial_rag.models import Document


@pytest.fixture
def sample_documents() -> list[Document]:
    return [
        Document(
            doc_id="coal_1",
            title="瓦斯规程",
            domain="coal_mine",
            source="规程",
            text=(
                "当瓦斯浓度达到1.0%时，必须停止工作并撤出人员。\n\n"
                "每班至少检查三次瓦斯浓度。"
            ),
        ),
        Document(
            doc_id="grid_1",
            title="变电站巡检",
            domain="power_grid",
            source="规程",
            text=(
                "主变压器顶层油温超过85℃时应立即报告值班长。\n\n"
                "红外测温发现触头温度超过80℃时应停电检修。"
            ),
        ),
        Document(
            doc_id="wind_1",
            title="风机振动",
            domain="wind_power",
            source="手册",
            text="齿轮箱振动速度超过4.5毫米每秒时发出预警。",
        ),
    ]


@pytest.fixture
def populated_backend(
    sample_documents: list[Document], tmp_path
) -> tuple[MilvusBackend, HashingEmbedder]:
    """Real Milvus engine (Milvus Lite file database), no in-memory backend."""
    embedder = HashingEmbedder(dim=64)
    backend = MilvusBackend(
        uri=str(tmp_path / "milvus_lite.db"),
        collection_name="test_kb",
        embed_dim=64,
    )
    Ingestor(backend, embedder, chunk_size=80, overlap=10).ingest(sample_documents)
    return backend, embedder