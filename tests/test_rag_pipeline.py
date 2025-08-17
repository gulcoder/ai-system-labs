from unittest.mock import MagicMock

import pytest

from src.rag_pipeline import RAGPipeline


@pytest.fixture
def rag(mocker):
    # Mock embeddings
    mock_embed = mocker.patch("src.rag_pipeline.client.embeddings.create")
    mock_embed.return_value = MagicMock(data=[MagicMock(embedding=[0.0] * 1536)])

    # Mock chat completion
    mock_chat = mocker.patch("src.rag_pipeline.client.chat.completions.create")
    mock_chat.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(content="> This is a citation from retrieved chunks.")
            )
        ]
    )

    r = RAGPipeline()
    r.build_index()
    return r


def test_retrieve(rag):
    results = rag.retrieve("sample query", k=3)
    assert len(results) >= 3


def test_answer_contains_citation(rag):
    ans = rag.answer("sample query", k=3)
    assert ">" in ans
