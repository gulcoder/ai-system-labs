"""
Text-to-Speech modul.

Använder OpenAI TTS-API för att konvertera text till tal och spara som .wav-fil.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def text_to_speech(text: str, voice: str, path: Path) -> Path:
    """
    Konvertera text till tal och spara som WAV.

    Args:
        text (str): Text att konvertera.
        voice (str): Röstnamn (t.ex. 'alloy', 'verse', 'calm').
        path (Path): Filväg där .wav ska sparas.

    Returns:
        Path: Sökvägen till den sparade filen.
    """
    if not text.strip():
        raise ValueError("Texten får inte vara tom.")

    response = client.audio.speech.create(
        model="gpt-4o-mini-tts", voice=voice, input=text
    )

    # Spara som .wav
    with open(path, "wb") as f:
        f.write(response.read())

    return path
