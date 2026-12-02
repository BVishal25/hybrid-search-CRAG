"""Unit tests for the Hybrid Search CRAG package."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from hybrid_search_crag import agent
from hybrid_search_crag.ingest import load_and_chunk_folder


def test_load_and_chunk_folder_reads_txt_and_md(tmp_path: Path) -> None:
    (tmp_path / "doc1.txt").write_text("Registration law section one.", encoding="utf-8")
    (tmp_path / "doc2.md").write_text("# Heading\nAmendment details.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    chunks = load_and_chunk_folder(tmp_path, chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 2
    assert {c["source"] for c in chunks} == {"doc1.txt", "doc2.md"}
    assert all(c["chunk_index"] == 0 for c in chunks)


def test_load_and_chunk_folder_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_and_chunk_folder(tmp_path / "missing")


def test_extract_text_handles_str_and_blocks() -> None:
    assert agent.extract_text("  hello world  ") == "hello world"
    assert agent.extract_text([{"text": "part 1 "}, {"text": "part 2"}]) == "part 1 part 2"


def test_route_after_grading() -> None:
    assert agent.route_after_grading({"confidence_score": "CORRECT"}) == "generate"
    assert agent.route_after_grading({"confidence_score": "AMBIGUOUS"}) == "transform_query"
    assert agent.route_after_grading({"confidence_score": "INCORRECT"}) == "transform_query"


def test_grade_documents_node_confidence_levels() -> None:
    async def _run():
        with patch.object(
            agent,
            "grade_single_doc",
            new=AsyncMock(side_effect=["yes", "yes"]),
        ):
            res_correct = await agent.grade_documents_node(
                {"query": "q", "documents": ["d1", "d2"]}
            )
        assert res_correct == {
            "documents": ["d1", "d2"],
            "confidence_score": "CORRECT",
            "web_search_needed": False,
        }

        with patch.object(
            agent,
            "grade_single_doc",
            new=AsyncMock(side_effect=["yes", "no"]),
        ):
            res_ambiguous = await agent.grade_documents_node(
                {"query": "q", "documents": ["d1", "d2"]}
            )
        assert res_ambiguous == {
            "documents": ["d1"],
            "confidence_score": "AMBIGUOUS",
            "web_search_needed": True,
        }

        with patch.object(
            agent,
            "grade_single_doc",
            new=AsyncMock(side_effect=["no", "no"]),
        ):
            res_incorrect = await agent.grade_documents_node(
                {"query": "q", "documents": ["d1", "d2"]}
            )
        assert res_incorrect == {
            "documents": [],
            "confidence_score": "INCORRECT",
            "web_search_needed": True,
        }

        res_empty = await agent.grade_documents_node({"query": "q", "documents": []})
        assert res_empty == {
            "documents": [],
            "confidence_score": "INCORRECT",
            "web_search_needed": True,
        }

    asyncio.run(_run())


def test_web_search_node_combines_or_replaces() -> None:
    fake_tool = AsyncMock()
    fake_tool.ainvoke = AsyncMock(return_value=[{"content": "web doc"}])

    async def _run():
        with patch.object(agent, "get_web_search_tool", return_value=fake_tool):
            amb = await agent.web_search_node(
                {
                    "query": "q",
                    "transformed_query": "q optimized",
                    "documents": ["local doc"],
                    "confidence_score": "AMBIGUOUS",
                }
            )
            inc = await agent.web_search_node(
                {
                    "query": "q",
                    "transformed_query": "q optimized",
                    "documents": ["local doc"],
                    "confidence_score": "INCORRECT",
                }
            )
        assert amb == {"documents": ["local doc", "web doc"]}
        assert inc == {"documents": ["web doc"]}

    asyncio.run(_run())


def test_compiled_graph_has_expected_nodes() -> None:
    node_names = set(agent.crag_app.get_graph().nodes.keys())
    assert {
        "retrieve_mcp",
        "grade_documents",
        "transform_query",
        "web_search",
        "generate",
    }.issubset(node_names)
