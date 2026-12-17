import os
import requests

from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL")
MODEL_NAME = os.getenv("MODEL_NAME")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", 2048))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", 60))

class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


def generate_embedding(text: str) -> list[float]:
    """
    Generate an embedding using BharatGen Param 2.

    Args:
        text: Input complaint text.

    Returns:
        A 2048-dimensional embedding vector.
    """

    api_key = os.getenv("API_KEY")

    if not api_key:
        raise EmbeddingError("API_KEY is not configured.")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "input": text.strip()
    }

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()
        embedding = result["data"][0]["embedding"]

        if not isinstance(embedding, list):
            raise EmbeddingError("Invalid embedding format.")

        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise EmbeddingError(
                f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
                f"received {len(embedding)}."
            )

        if not all(
            isinstance(value, (int, float)) and
            not isinstance(value, bool)
            for value in embedding
        ):
            raise EmbeddingError("Embedding contains invalid values.")

        return embedding

    except requests.RequestException as error:
        raise EmbeddingError(
            f"Param 2 API request failed: {error}"
        ) from error

    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise EmbeddingError(
            f"Invalid API response: {error}"
        ) from error