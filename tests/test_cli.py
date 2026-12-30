from __future__ import annotations

import json

import pytest

from milvus_industrial_rag.cli import main


def _use_milvus_lite(monkeypatch, tmp_path, filename: str = "milvus.db") -> str:
    uri = str(tmp_path / filename)
    for key in (
        "MILVUS_URI",
        "MILVUS_USER",
        "MILVUS_PASSWORD",
        "MILVUS_TOKEN",
        "MILVUS_RAG_URI",
        "MILVUS_RAG_USER",
        "MILVUS_RAG_PASSWORD",
        "MILVUS_RAG_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MILVUS_RAG_URI", uri)
    monkeypatch.setenv("MILVUS_RAG_DATABASE", "default")
    return uri


def test_demo_runs_against_real_milvus_engine(monkeypatch, tmp_path, capsys) -> None:
    uri = _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["demo"]) == 0
    captured = capsys.readouterr()
    assert "Milvus 后端演示" in captured.out
    assert "不走内存后端" in captured.out
    assert "database=default" in captured.out
    assert "collection=industrial_kb" in captured.out
    assert "已加载文档 8 篇" in captured.out
    assert "必须停止工作" in captured.out
    assert "引用：" in captured.out
    assert captured.err == ""
    assert (tmp_path / "milvus.db").exists()
    assert uri == str(tmp_path / "milvus.db")


def test_ingest_then_search_and_ask(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    path = tmp_path / "docs.jsonl"
    docs = [
        {
            "doc_id": "pump_1",
            "title": "离心泵点检",
            "domain": "chemical",
            "source": "点检标准",
            "text": "轴承温度超过70℃时应切换至备用泵并检查润滑。",
        },
        {
            "doc_id": "fan_1",
            "title": "通风机点检",
            "domain": "coal_mine",
            "source": "点检标准",
            "text": "风机轴承温度超过75℃时应停机检查润滑脂。",
        },
    ]
    path.write_text("\n".join(json.dumps(doc) for doc in docs), encoding="utf-8")
    assert main(["ingest", str(path), "--collection", "pump_kb", "--embed-dim", "64"]) == 0
    captured = capsys.readouterr()
    assert "已写入 Milvus collection pump_kb：文档 2 篇" in captured.out
    assert "chunk 2 个" in captured.out

    assert main(
        [
            "search",
            "轴承温度超过多少切换备用泵",
            "--collection",
            "pump_kb",
            "--embed-dim",
            "64",
            "--top-k",
            "2",
        ]
    ) == 0
    captured = capsys.readouterr()
    assert "检索到 2 条结果" in captured.out
    assert "pump_1" in captured.out

    assert main(
        [
            "ask",
            "轴承温度超过多少切换备用泵",
            "--collection",
            "pump_kb",
            "--embed-dim",
            "64",
            "--domain",
            "chemical",
            "--top-k",
            "1",
        ]
    ) == 0
    captured = capsys.readouterr()
    assert "70℃" in captured.out
    assert "引用：" in captured.out
    assert "pump_1" in captured.out


def test_ask_with_domain_filter_after_demo_ingest(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["demo"]) == 0
    capsys.readouterr()
    assert main(
        ["ask", "主变压器油温超过多少需要报告值班长", "--domain", "power_grid", "--top-k", "1"]
    ) == 0
    captured = capsys.readouterr()
    assert "85℃" in captured.out
    assert "引用：" in captured.out
    assert "grid_001" in captured.out


def test_empty_query_returns_zero_hits(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["search", "   "]) == 0
    captured = capsys.readouterr()
    assert "检索到 0 条结果" in captured.out


def test_lexical_mode_uses_bm25_on_milvus_backend(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["demo"]) == 0
    capsys.readouterr()
    assert main(
        ["search", "瓦斯浓度超限撤出人员", "--mode", "lexical", "--top-k", "2"]
    ) == 0
    captured = capsys.readouterr()
    assert "检索到" in captured.out
    assert "coal_001" in captured.out


def test_invalid_combinations_report_errors(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["ingest", str(tmp_path / "missing.jsonl")]) == 2
    assert "document file not found" in capsys.readouterr().err

    assert main(["demo", "--top-k", "0"]) == 2
    assert "top_k must be positive" in capsys.readouterr().err

    assert main(["search", "瓦斯", "--user", "root"]) == 2
    assert "username and password must be provided together" in capsys.readouterr().err

    assert main(["ask", "瓦斯", "--llm-base-url", "https://llm.example/v1"]) == 2
    assert "must be provided together" in capsys.readouterr().err


def test_argparse_rejects_unknown_mode() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["demo", "--mode", "bogus"])
    assert exc_info.value.code == 2


def test_eval_runs_against_real_milvus_engine(monkeypatch, tmp_path, capsys) -> None:
    _use_milvus_lite(monkeypatch, tmp_path)
    assert main(["demo"]) == 0
    capsys.readouterr()
    report_path = tmp_path / "eval-report.json"
    assert main(["eval", "--json-report", str(report_path)]) == 0
    captured = capsys.readouterr()
    assert "评测问题 23 条" in captured.out
    assert "recall@3=" in captured.out
    assert "nDCG@3=" in captured.out
    assert "unanswerable_refusal_rate=" in captured.out
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["summary"]["total"] == 23
    assert payload["config"]["top_k"] == 3


def test_memory_backend_option_is_gone() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["search", "瓦斯", "--backend", "memory"])
    assert exc_info.value.code == 2