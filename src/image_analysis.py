# src/image_analysis.py
import os
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


def analyze_image(image_url: str) -> Dict[str, str]:
    """
    Analyze an image using OpenAI's Vision API.

    Args:
        image_url (str): The URL of the image to analyze.

    Returns:
        Dict[str, str]: A dictionary containing a textual description of the image.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Vision-capable model
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in detail."},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        max_tokens=200,
    )

    description = response.choices[0].message.content.strip()
    return {"description": description}
