from pathlib import Path

import pytest

from src.tts import text_to_speech


class MockSpeechResponse:
    def read(self):
        return b"fake wav data"


def test_text_to_speech_creates_file(monkeypatch, tmp_path):
    # Mocka API-anropet
    monkeypatch.setattr(
        "src.tts.client.audio.speech.create", lambda **kwargs: MockSpeechResponse()
    )

    file_path = tmp_path / "output.wav"

    result = text_to_speech("Hej världen", "alloy", file_path)

    assert result.exists()
    assert result.stat().st_size > 0


def test_text_to_speech_raises_on_empty_text(tmp_path):
    with pytest.raises(ValueError):
        text_to_speech("   ", "alloy", tmp_path / "output.wav")
