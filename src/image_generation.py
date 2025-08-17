# src/image_generation.py
import base64
import os
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


def generate_image(prompt: str, size: str = "1024x1024") -> Dict[str, str]:
    """
    Generate an image using OpenAI's image generation API.

    Args:
        prompt (str): The description of the image to generate.
        size (str): The size of the image, e.g., "1024x1024".

    Returns:
        Dict[str, str]: A dictionary containing the image URL and alt text.
    """
    response = client.images.generate(
        model="gpt-image-1", prompt=prompt, size=size, n=1
    )

    # image_url = response.data[0].url
    # return {"url": image_url, "alt_text": prompt}
    data = response.data[0]

    if hasattr(data, "url") and data.url is not None:
        image_url = data.url
        return {"url": image_url, "alt_text": prompt}

    elif hasattr(data, "b64_json") and data.b64_json is not None:
        # Spara bilden lokalt
        image_bytes = base64.b64decode(data.b64_json)
        file_name = "generated_image.png"
        with open(file_name, "wb") as f:
            f.write(image_bytes)
        return {"url": file_name, "alt_text": prompt}

    # Om inget finns
    return {"url": None, "alt_text": prompt}
