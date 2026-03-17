import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Must be set BEFORE any app module is imported — pydantic-settings reads on first import.
# Local dev:  backend/app/tests/ → ../../../data = project-root/data/
# Docker:     /app/app/tests/   → ../../../data = /data (wrong), use ../../data = /app/data
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_local  = os.path.abspath(os.path.join(_TESTS_DIR, "../../../data"))
_docker = os.path.abspath(os.path.join(_TESTS_DIR, "../../data"))
_DATA_DIR = _local if os.path.isdir(_local) else _docker
os.environ["DATA_DIR"] = _DATA_DIR
os.environ.setdefault("VECTOR_STORE", "memory")          # no Qdrant needed locally
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("EMBEDDING_MODEL", "text-embedding-3-small")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-mock")  # triggers OpenAI code path


@pytest.fixture(scope="session")
def mock_openai():
    """
    Patch openai.OpenAI so tests never hit the real API.

    embeddings.create: returns one fixed 1536-dim vector PER INPUT text so
    that embed_batch(N texts) correctly produces N vectors (avoids zip truncation).
    chat.completions.create: returns a canned response.
    """
    fixed_vector = [0.01] * 1536

    def _embeddings_side_effect(*args, **kwargs):
        texts = kwargs.get("input", args[1] if len(args) > 1 else [])
        items = []
        for _ in texts:
            item = MagicMock()
            item.embedding = fixed_vector
            items.append(item)
        resp = MagicMock()
        resp.data = items
        return resp

    # Non-streaming response (kept for any direct .generate() calls)
    chat_choice = MagicMock()
    chat_choice.message.content = "Stub answer from mock LLM."
    chat_resp = MagicMock()
    chat_resp.choices = [chat_choice]

    # Streaming response — one chunk containing the full canned text
    stream_chunk = MagicMock()
    stream_chunk.choices[0].delta.content = "Stub answer from mock LLM."

    def _chat_side_effect(*args, **kwargs):
        if kwargs.get("stream", False):
            return iter([stream_chunk])
        return chat_resp

    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = _embeddings_side_effect
    mock_client.chat.completions.create.side_effect = _chat_side_effect

    with patch("openai.OpenAI", return_value=mock_client):
        yield mock_client


@pytest.fixture(scope="session")
def client(mock_openai):
    # Import app only inside fixture so env vars above are in place and the
    # openai.OpenAI patch is active when RAGEngine.__init__ runs.
    from app.main import app  # noqa: PLC0415
    return TestClient(app)
