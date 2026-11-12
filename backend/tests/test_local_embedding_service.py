import subprocess
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_MODEL,
    LocalEmbeddingService,
)


@pytest.fixture(autouse=True)
def reset_embedding_cache(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield


def test_importing_app_main_does_not_load_embedding_model():
    code = (
        "import sys; "
        "import app.main; "
        "from app.services.embeddings import local_embedding_service as les; "
        "assert 'sentence_transformers' not in sys.modules; "
        "assert les._MODEL_CACHE == {}; "
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"
    assert "OK" in result.stdout


def test_instantiation_does_not_load_model(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    service = LocalEmbeddingService()

    assert service.model_name == DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    factory.assert_not_called()
    assert local_embedding_service._MODEL_CACHE == {}


def test_first_generate_embedding_loads_model_and_preserves_output(monkeypatch):
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([0.1, 0.2, 0.3], dtype=float)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    service = LocalEmbeddingService()
    factory.assert_not_called()

    vector = service.generate_embedding("hello world")

    factory.assert_called_once_with("BAAI/bge-small-en-v1.5")
    fake_model.encode.assert_called_once_with("hello world", normalize_embeddings=True)
    assert vector == [0.1, 0.2, 0.3]
    assert isinstance(vector, list)


def test_subsequent_calls_and_multiple_instances_share_cached_model(monkeypatch):
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([0.5, 0.5], dtype=float)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    service_a = LocalEmbeddingService()
    service_b = LocalEmbeddingService()
    service_c = LocalEmbeddingService()

    vec1 = service_a.generate_embedding("first query")
    vec2 = service_a.generate_embedding("second query")
    vec3 = service_b.generate_embedding("third query")
    vec4 = service_c.generate_embedding("fourth query")

    factory.assert_called_once_with("BAAI/bge-small-en-v1.5")
    assert fake_model.encode.call_count == 4
    assert service_a._get_model() is service_b._get_model() is service_c._get_model()
    assert vec1 == vec2 == vec3 == vec4 == [0.5, 0.5]


def test_bge_query_prefix_settings_defaults_and_trailing_space():
    defaults = Settings()
    assert defaults.BGE_QUERY_PREFIX_ENABLED is True
    assert (
        defaults.BGE_QUERY_PREFIX
        == "Represent this sentence for searching relevant passages: "
    )
    assert defaults.BGE_QUERY_PREFIX.endswith(" ")

    disabled = Settings(
        BGE_QUERY_PREFIX_ENABLED=False,
        BGE_QUERY_PREFIX="Custom prompt: ",
    )
    assert disabled.BGE_QUERY_PREFIX_ENABLED is False
    assert disabled.BGE_QUERY_PREFIX == "Custom prompt: "

    with pytest.raises(ValidationError):
        Settings(BGE_QUERY_PREFIX="")
    with pytest.raises(ValidationError):
        Settings(BGE_QUERY_PREFIX="   ")


def test_generate_query_embedding_respects_enabled_flag_and_keeps_raw_methods_unprefixed(
    monkeypatch,
):
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([[0.25, 0.75]], dtype=float)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", False)
    service = LocalEmbeddingService()

    # Disabled: query embedding stays raw
    fake_model.encode.return_value = np.array([0.1, 0.9], dtype=float)
    vec_disabled = service.generate_query_embedding("how does auth work?")
    fake_model.encode.assert_called_with(
        "how does auth work?",
        normalize_embeddings=True,
    )
    assert vec_disabled == [0.1, 0.9]

    # Enabled: dedicated query method prepends exact prefix with trailing space
    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)
    vec_enabled = service.generate_query_embedding("how does auth work?")
    expected_prefixed = f"{DEFAULT_BGE_QUERY_PREFIX}how does auth work?"
    fake_model.encode.assert_called_with(
        expected_prefixed,
        normalize_embeddings=True,
    )
    assert vec_enabled == [0.1, 0.9]

    # Raw generate_embedding() and generate_embeddings() remain strictly unprefixed
    service.generate_embedding("raw chunk content")
    fake_model.encode.assert_called_with(
        "raw chunk content",
        normalize_embeddings=True,
    )

    fake_model.encode.return_value = np.array([[0.6, 0.8]], dtype=float)
    batch_vecs = service.generate_embeddings(["chunk alpha"], expected_dimension=2)
    fake_model.encode.assert_called_with(
        ["chunk alpha"],
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
    )
    assert batch_vecs == [[0.6, 0.8]]


def test_generate_query_embedding_restricts_prefix_to_bge_small_en_v15(monkeypatch):
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([0.3, 0.7], dtype=float)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)
    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)

    other_service = LocalEmbeddingService(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vec = other_service.generate_query_embedding("find token parser")

    fake_model.encode.assert_called_once_with(
        "find token parser",
        normalize_embeddings=True,
    )
    assert vec == [0.3, 0.7]
