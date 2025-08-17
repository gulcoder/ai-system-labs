# tests/test_image_generation.py
import base64
import importlib
from unittest.mock import MagicMock, mock_open, patch

import pytest

# --- Mocks för olika API-svar ---


@pytest.fixture
def mock_url_response():
    """Mock för ett svar som innehåller en URL."""

    class MockData:
        def __init__(self):
            self.url = "https://example.com/fake_image.png"
            self.b64_json = None  # Viktigt att denna är None

    class MockResponse:
        def __init__(self):
            self.data = [MockData()]

    return MockResponse()


@pytest.fixture
def mock_b64_response():
    """Mock för ett svar som innehåller base64-data."""

    class MockData:
        def __init__(self):
            self.url = None
            # Enkel base64-sträng som motsvarar texten "test"
            self.b64_json = base64.b64encode(b"test").decode("utf-8")

    class MockResponse:
        def __init__(self):
            self.data = [MockData()]

    return MockResponse()


@pytest.fixture
def mock_empty_response():
    """Mock för ett svar som varken innehåller URL eller base64-data."""

    class MockData:
        def __init__(self):
            self.url = None
            self.b64_json = None

    class MockResponse:
        def __init__(self):
            self.data = [MockData()]

    return MockResponse()


# --- Dina befintliga tester (med en liten justering) ---


@patch("src.image_generation.client")
def test_generate_image_returns_url(mock_client, mock_url_response):
    """Testar att URL-vägen fungerar korrekt."""
    mock_client.images.generate.return_value = mock_url_response
    from src.image_generation import generate_image

    result = generate_image("A cute cat", size="512x512")

    mock_client.images.generate.assert_called_once_with(
        model="gpt-image-1", prompt="A cute cat", size="512x512", n=1
    )
    assert isinstance(result, dict)
    assert result["url"] == "https://example.com/fake_image.png"
    assert result["alt_text"] == "A cute cat"


# Detta test är egentligen inte nödvändigt eftersom pytest-cov hanterar
# toppnivå-kod, men det skadar inte att ha kvar det.
def test_top_level_code_is_executed(monkeypatch):
    """Testar att top-level-kod i image_generation.py täcks."""
    mock_client_instance = MagicMock()
    monkeypatch.setattr(
        "src.image_generation.OpenAI", lambda api_key: mock_client_instance
    )
    monkeypatch.setattr("src.image_generation.load_dotenv", lambda: None)
    monkeypatch.setattr("src.image_generation.os.getenv", lambda key: "fake-key")

    import src.image_generation

    importlib.reload(src.image_generation)


# --- NYA TESTER FÖR ATT NÅ 100% TÄCKNING ---


@patch("src.image_generation.client")
@patch("builtins.open", new_callable=mock_open)  # Mockar filhantering
def test_generate_image_handles_b64_json(
    mock_file_open, mock_client, mock_b64_response
):
    """Testar att b64_json-vägen fungerar och försöker skriva en fil."""
    mock_client.images.generate.return_value = mock_b64_response
    from src.image_generation import generate_image

    result = generate_image("A robot dog")

    # Kontrollera att filen försökte skrivas
    mock_file_open.assert_called_once_with("generated_image.png", "wb")
    handle = mock_file_open()
    handle.write.assert_called_once_with(b"test")  # Den avkodade base64-datan

    # Kontrollera att resultatet är korrekt
    assert result["url"] == "generated_image.png"
    assert result["alt_text"] == "A robot dog"


@patch("src.image_generation.client")
def test_generate_image_handles_no_data(mock_client, mock_empty_response):
    """Testar fallback-vägen när varken url eller b64_json finns."""
    mock_client.images.generate.return_value = mock_empty_response
    from src.image_generation import generate_image

    result = generate_image("An empty void")

    assert result["url"] is None
    assert result["alt_text"] == "An empty void"
