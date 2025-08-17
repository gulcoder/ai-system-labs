# src/text_generation.py
import logging
import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI

# Ladda API-nyckel från .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prompt-mallar
PROMPT_TEMPLATES = {
    "creative": (
        "Skriv en kreativ text om följande ämne:\n{prompt}\n"
        "Var lekfull och fantasi-driv."
    ),
    "concise": (
        "Skriv en kort och koncis text om följande ämne:\n{prompt}\n"
        "Håll dig till kärnan."
    ),
    "factual": (
        "Skriv en faktabaserad och korrekt text om följande ämne:\n{prompt}\n"
        "Ge pålitlig information."
    ),
}


def generate_text(prompt: str, style: Literal["creative", "concise", "factual"]) -> str:
    """
    Genererar text med OpenAI LLM baserat på vald stil.

    Args:
        prompt (str): Text att utgå ifrån.
        style (Literal["creative", "concise", "factual"]): Stil på texten.

    Returns:
        str: Genererad text.
    """
    if style not in PROMPT_TEMPLATES:
        raise ValueError(
            f"Ogiltig style '{style}'. Välj en av: {list(PROMPT_TEMPLATES.keys())}"
        )

    final_prompt = PROMPT_TEMPLATES[style].format(prompt=prompt)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": final_prompt}],
        temperature=0.7,
    )

    text = response.choices[0].message.content.strip()
    tokens_used = getattr(response.usage, "total_tokens", None)
    if tokens_used is not None:
        logger.info("Tokens used: %d", tokens_used)

    return text
