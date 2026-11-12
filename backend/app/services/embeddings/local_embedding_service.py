import math
import threading
from collections.abc import Sequence
from typing import Any

from app.core.config import settings

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSION = 384
BGE_QUERY_PREFIX_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Kept at module scope so tests can monkeypatch it without importing
# sentence_transformers eagerly at application startup.
SentenceTransformer: Any = None

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_UNSET = object()


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer (>= 1), got {value!r}.")
    return value


def _to_float_vector(raw_vector: Any) -> list[float]:
    seq = raw_vector.tolist() if hasattr(raw_vector, "tolist") else raw_vector
    if not isinstance(seq, (list, tuple)):
        raise ValueError(
            f"Expected a 1D embedding vector sequence, got {type(raw_vector).__name__}."
        )
    vec = [float(item) for item in seq]
    if not vec:
        raise ValueError("Generated embedding vector cannot be empty.")
    for val in vec:
        if not math.isfinite(val):
            raise ValueError("Generated embedding vector contains non-finite values.")
    return vec


def format_query_for_embedding(
    query: str,
    *,
    model_name: str,
    prefix_enabled: bool,
    query_prefix: str,
) -> str:
    """
    Apply BGE query instruction prefix only when explicitly enabled and only for
    BAAI/bge-small-en-v1.5, preserving the exact prefix (including trailing space).
    """
    if not prefix_enabled:
        return query
    if model_name.strip() != BGE_QUERY_PREFIX_MODEL:
        return query
    if not query_prefix or not query_prefix.strip():
        return query
    if query.startswith(query_prefix):
        return query
    return f"{query_prefix}{query}"


class LocalEmbeddingService:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int | None = None,
        expected_dimension: int | None = DEFAULT_EMBEDDING_DIMENSION,
        *,
        query_prefix_enabled: bool | None = None,
        query_prefix: str | None = None,
    ):
        self.model_name = model_name
        resolved_batch_size = (
            settings.EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
        )
        self.batch_size = _validate_positive_int(resolved_batch_size, "batch_size")
        if expected_dimension is not None:
            _validate_positive_int(expected_dimension, "expected_dimension")
        self.expected_dimension = expected_dimension
        if query_prefix_enabled is not None and not isinstance(query_prefix_enabled, bool):
            raise ValueError(
                "query_prefix_enabled must be a bool or None, "
                f"got {query_prefix_enabled!r}."
            )
        self._query_prefix_enabled = query_prefix_enabled
        if query_prefix is not None:
            if not isinstance(query_prefix, str) or not query_prefix.strip():
                raise ValueError("query_prefix must be a non-empty string.")
        self._query_prefix = query_prefix

    @property
    def query_prefix_enabled(self) -> bool:
        if self._query_prefix_enabled is not None:
            return self._query_prefix_enabled
        return bool(settings.BGE_QUERY_PREFIX_ENABLED)

    @property
    def query_prefix(self) -> str:
        if self._query_prefix is not None:
            return self._query_prefix
        return str(settings.BGE_QUERY_PREFIX)

    @classmethod
    def _get_model(cls, model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached

        with _MODEL_LOCK:
            cached = _MODEL_CACHE.get(model_name)
            if cached is not None:
                return cached

            model_cls = SentenceTransformer
            if model_cls is None:
                from sentence_transformers import (
                    SentenceTransformer as _SentenceTransformer,
                )

                model_cls = _SentenceTransformer

            model = model_cls(model_name)
            _MODEL_CACHE[model_name] = model
            return model

    def generate_embedding(
        self,
        text: str,
    ) -> list[float]:
        model = self._get_model(self.model_name)
        embedding = model.encode(
            text,
            normalize_embeddings=True,
        )

        return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)

    def generate_query_embedding(
        self,
        query: str,
    ) -> list[float]:
        formatted_query = format_query_for_embedding(
            query,
            model_name=self.model_name,
            prefix_enabled=self.query_prefix_enabled,
            query_prefix=self.query_prefix,
        )
        return self.generate_embedding(formatted_query)

    def generate_embeddings(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        expected_dimension: Any = _UNSET,
    ) -> list[list[float]]:
        default_batch = getattr(self, "batch_size", settings.EMBEDDING_BATCH_SIZE)
        resolved_batch_size = _validate_positive_int(
            default_batch if batch_size is None else batch_size,
            "batch_size",
        )

        if expected_dimension is _UNSET:
            resolved_dim = getattr(
                self,
                "expected_dimension",
                DEFAULT_EMBEDDING_DIMENSION,
            )
        else:
            resolved_dim = expected_dimension
            if resolved_dim is not None:
                _validate_positive_int(resolved_dim, "expected_dimension")

        text_list = list(texts)
        if not text_list:
            return []

        model = self._get_model(self.model_name)
        results: list[list[float]] = []

        for start in range(0, len(text_list), resolved_batch_size):
            batch_texts = text_list[start : start + resolved_batch_size]
            raw_batch = model.encode(
                batch_texts,
                batch_size=resolved_batch_size,
                normalize_embeddings=True,
            )
            converted_batch = (
                raw_batch.tolist() if hasattr(raw_batch, "tolist") else list(raw_batch)
            )
            if len(converted_batch) != len(batch_texts):
                raise ValueError(
                    f"Embedding batch count mismatch: expected {len(batch_texts)} "
                    f"vectors, received {len(converted_batch)}."
                )

            for raw_vec in converted_batch:
                vec = _to_float_vector(raw_vec)
                if resolved_dim is None:
                    resolved_dim = len(vec)
                elif len(vec) != resolved_dim:
                    raise ValueError(
                        f"Invalid embedding dimension: expected {resolved_dim}, "
                        f"got {len(vec)}."
                    )
                results.append(vec)

        return results
