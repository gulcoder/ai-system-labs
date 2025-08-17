# tests/test_text_generation.py
from unittest.mock import patch

import pytest

from src.text_generation import client, generate_text


@pytest.fixture
def mock_openai_response():
    """Mockat OpenAI-svar."""

    class MockChoice:
        message = type("Message", (), {"content": "Testtext"})()

    class MockUsage:
        total_tokens = 42

    class MockResponse:
        choices = [MockChoice()]
        usage = MockUsage()

    return MockResponse()


@patch.object(client.chat.completions, "create")
def test_generate_text_returns_string(mock_create, mock_openai_response):
    """Testar att funktionen returnerar en sträng för creative."""
    mock_create.return_value = mock_openai_response
    result = generate_text("AI i framtiden", style="creative")
    assert isinstance(result, str)
    assert result == "Testtext"


@patch.object(client.chat.completions, "create")
@pytest.mark.parametrize("style", ["creative", "concise", "factual"])
def test_generate_text_various_styles(mock_create, mock_openai_response, style):
    """Testar att alla stilar fungerar."""
    mock_create.return_value = mock_openai_response
    result = generate_text("Testämne", style=style)
    assert result == "Testtext"


def test_generate_text_invalid_style():
    """Testar att ogiltig stil ger ValueError."""
    from src.text_generation import PROMPT_TEMPLATES

    invalid_style = "funny"
    with pytest.raises(ValueError) as excinfo:
        generate_text("Test", style=invalid_style)
    assert "Ogiltig style" in str(excinfo.value)
    assert any(k in str(excinfo.value) for k in PROMPT_TEMPLATES.keys())
