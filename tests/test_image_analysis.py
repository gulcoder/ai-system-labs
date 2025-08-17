# tests/test_image_analysis.py
from unittest.mock import patch

import pytest

from src.image_analysis import analyze_image, client


@pytest.fixture
def mock_analysis_response():
    class MockChoice:
        message = type("Message", (), {"content": "A detailed description"})()

    class MockResponse:
        choices = [MockChoice()]

    return MockResponse()


@patch.object(client.chat.completions, "create")
def test_analyze_image_returns_description(mock_create, mock_analysis_response):
    mock_create.return_value = mock_analysis_response
    result = analyze_image("https://example.com/fake_image.png")
    assert isinstance(result, dict)
    assert result["description"] == "A detailed description"
