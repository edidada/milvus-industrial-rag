from __future__ import annotations

import json

import pytest

from milvus_industrial_rag.cli import main


def test_demo_runs_offline_without_milvus(capsys) -> None:
    assert main(["demo"]) == 0
    captured = capsys.readouterr()
    assert "离线演示：内存后端（无需 Milvus 服务）" in captured.out
    assert "已加载文档 8 篇" in captured.out
    assert "问题：" in captured.out
    assert "回答：" in captured.out
    assert "引用：" in captured.out
    assert "必须停止工作" in captured.out
    assert captured.err == ""


def test_search_with_memory_backend_from_jsonl(tmp_path, capsys) -> None:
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
    assert main(["search", "轴承温度超过多少切换备用泵", "--data", str(path), "--top-k", "2"]) == 0
    captured = capsys.readouterr()
    assert "检索到 2 条结果" in captured.out
    assert "pump_1" in captured.out
    assert "[memory] 已加载 2 篇文档" in captured.err


def test_ask_with_domain_filter(capsys) -> None:
    assert main(["ask", "主变压器油温超过多少需要报告值班长", "--domain", "power_grid", "--top-k", "1"]) == 0
    captured = capsys.readouterr()
    assert "85℃" in captured.out
    assert "引用：" in captured.out
    assert "grid_001" in captured.out


def test_ask_in_lexical_mode(capsys) -> None:
    assert main(["ask", "齿轮箱振动速度预警", "--mode", "lexical", "--top-k", "1"]) == 0
    captured = capsys.readouterr()
    assert "4.5" in captured.out
    assert "引用：" in captured.out


def test_empty_query_returns_zero_hits(capsys) -> None:
    assert main(["search", "   "]) == 0
    captured = capsys.readouterr()
    assert "检索到 0 条结果" in captured.out


def test_invalid_combinations_report_errors(tmp_path, capsys) -> None:
    assert main(["search", "瓦斯", "--data", str(tmp_path / "missing.jsonl")]) == 2
    assert "错误：" in capsys.readouterr().err

    assert main(["search", "瓦斯", "--backend", "milvus", "--data", str(tmp_path / "x.jsonl")]) == 2
    assert "--data 仅用于 memory 后端" in capsys.readouterr().err

    assert main(["ingest", str(tmp_path / "missing.jsonl")]) == 2
    assert "document file not found" in capsys.readouterr().err

    assert main(["demo", "--top-k", "0"]) == 2
    assert "top_k must be positive" in capsys.readouterr().err


def test_argparse_rejects_unknown_mode() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["demo", "--mode", "bogus"])
    assert exc_info.value.code == 2