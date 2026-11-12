from __future__ import annotations

import logging
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass, replace
from typing import Any, TypeVar

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_DEVICE = "cpu"
SUPPORTED_RERANKER_DEVICES = ("cpu", "cuda", "mps", "auto")

# Kept at module scope so tests can monkeypatch it without importing
# sentence_transformers eagerly at application startup.
CrossEncoder: Any = None

_RERANKER_CACHE: dict[tuple[str, str, int, bool], Any] = {}
_RERANKER_LOCK = threading.Lock()

T = TypeVar("T")


def clear_reranker_cache() -> None:
    """Clear the process-level cached cross-encoder models."""
    with _RERANKER_LOCK:
        _RERANKER_CACHE.clear()


def validate_reranker_model_name(model_name: str) -> str:
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"model_name must be a non-empty string, got {model_name!r}.")
    return model_name.strip()


def validate_reranker_int_bound(
    value: int,
    field_name: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > maximum
    ):
        raise ValueError(
            f"{field_name} must be an integer between {minimum} and {maximum}, "
            f"got {value!r}."
        )
    return int(value)


def validate_reranker_device(device: str) -> str:
    if not isinstance(device, str):
        raise ValueError(f"device must be a string, got {device!r}.")
    normalized = device.strip().lower()
    if normalized in SUPPORTED_RERANKER_DEVICES:
        return normalized
    if normalized.startswith("cuda:") and normalized[5:].isdigit():
        return normalized
    raise ValueError(
        "device must be 'cpu', 'cuda', 'cuda:<index>', 'mps', or 'auto', "
        f"got {device!r}."
    )


def resolve_reranker_device(device: str) -> str:
    """
    Resolve configured device into a concrete runtime device string.

    Only imports torch when `device == "auto"` so CPU-default startup and
    explicit device selections avoid eager torch imports.
    """
    validated = validate_reranker_device(device)
    if validated != "auto":
        return validated
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def logit_to_monotonic_distance(score: float) -> float:
    """
    Map a finite cross-encoder logit score monotonically onto [0.0, 1.0].

    Uses 1 / (1 + exp(score)) (= 1 - sigmoid(score)) so higher cross-encoder
    scores map strictly to smaller distances without 1.0 - sigmoid cancellation.
    """
    if not math.isfinite(score):
        return 1.0
    if score >= 709.0:
        return 0.0
    if score <= -709.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(float(score)))


def format_candidate_for_reranking(
    document: str,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """
    Build a transient metadata-enriched scoring string for cross-encoder inference
    without mutating either the original document or its metadata mapping.
    """
    meta = metadata or {}
    parts: list[str] = []

    file_path = str(meta.get("file_path") or "").strip()
    if file_path:
        parts.append(f"File: {file_path}")

    language = str(meta.get("language") or "").strip()
    if language:
        parts.append(f"Language: {language}")

    chunk_type = str(meta.get("chunk_type") or "").strip()
    if chunk_type:
        parts.append(f"Type: {chunk_type}")

    symbol_name = str(meta.get("symbol_name") or "").strip()
    if symbol_name:
        parts.append(f"Symbol: {symbol_name}")

    start_line = meta.get("start_line")
    end_line = meta.get("end_line")
    if isinstance(start_line, int) and not isinstance(start_line, bool) and start_line > 0:
        if isinstance(end_line, int) and not isinstance(end_line, bool) and end_line >= start_line:
            parts.append(f"Lines: {start_line}-{end_line}")
        else:
            parts.append(f"Lines: {start_line}")

    if not parts:
        return str(document)
    return f"{' | '.join(parts)}\n{document}"


def _convert_raw_scores(raw_scores: Any, expected_count: int) -> list[float]:
    seq = raw_scores.tolist() if hasattr(raw_scores, "tolist") else raw_scores
    if isinstance(seq, (int, float)) and expected_count == 1:
        seq = [seq]
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise ValueError(
            f"Expected sequence of cross-encoder scores, got {type(raw_scores).__name__}."
        )
    if len(seq) != expected_count:
        raise ValueError(
            f"Reranker score count mismatch: expected {expected_count}, got {len(seq)}."
        )

    converted: list[float] = []
    for item in seq:
        val_seq = item.tolist() if hasattr(item, "tolist") else item
        if isinstance(val_seq, Sequence) and not isinstance(val_seq, (str, bytes)):
            if len(val_seq) != 1:
                raise ValueError(
                    f"Expected scalar reranker score per pair, got length {len(val_seq)}."
                )
            score = float(val_seq[0])
        else:
            score = float(val_seq)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite cross-encoder score encountered: {score!r}.")
        converted.append(score)
    return converted


class LocalRerankerService:
    """
    Lazy-loaded, thread-safe local cross-encoder reranker backed by
    `sentence_transformers.CrossEncoder`.
    """

    def __init__(
        self,
        *,
        model_name: str | None = None,
        candidate_count: int | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        raw_model = settings.RERANKER_MODEL if model_name is None else model_name
        raw_candidates = (
            settings.RERANKER_CANDIDATE_COUNT
            if candidate_count is None
            else candidate_count
        )
        raw_batch = settings.RERANKER_BATCH_SIZE if batch_size is None else batch_size
        raw_max_len = settings.RERANKER_MAX_LENGTH if max_length is None else max_length
        raw_device = settings.RERANKER_DEVICE if device is None else device

        self.model_name = validate_reranker_model_name(raw_model)
        self.candidate_count = validate_reranker_int_bound(
            raw_candidates,
            "candidate_count",
            minimum=1,
            maximum=500,
        )
        self.batch_size = validate_reranker_int_bound(
            raw_batch,
            "batch_size",
            minimum=1,
            maximum=256,
        )
        self.max_length = validate_reranker_int_bound(
            raw_max_len,
            "max_length",
            minimum=64,
            maximum=8192,
        )
        self.device = validate_reranker_device(raw_device)
        self.local_files_only = bool(local_files_only)

    @classmethod
    def _get_model(
        cls,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str = DEFAULT_RERANKER_DEVICE,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> Any:
        validated_name = validate_reranker_model_name(model_name)
        resolved_device = resolve_reranker_device(device)
        validated_max_len = validate_reranker_int_bound(
            max_length,
            "max_length",
            minimum=64,
            maximum=8192,
        )
        cache_key = (validated_name, resolved_device, validated_max_len, bool(local_files_only))

        cached = _RERANKER_CACHE.get(cache_key)
        if cached is not None:
            return cached

        with _RERANKER_LOCK:
            cached = _RERANKER_CACHE.get(cache_key)
            if cached is not None:
                return cached

            model_cls = CrossEncoder
            if model_cls is None:
                from sentence_transformers import CrossEncoder as _CrossEncoder

                model_cls = _CrossEncoder

            kwargs: dict[str, Any] = {
                "device": resolved_device,
                "max_length": validated_max_len,
            }
            if local_files_only:
                kwargs["local_files_only"] = True

            model = model_cls(validated_name, **kwargs)
            _RERANKER_CACHE[cache_key] = model
            return model

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        doc_list = [str(doc) for doc in documents]
        if not doc_list:
            return []

        model = self._get_model(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
            local_files_only=self.local_files_only,
        )
        pairs = [[query, doc] for doc in doc_list]
        raw_scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return _convert_raw_scores(raw_scores, len(doc_list))

    def rerank(
        self,
        query: str,
        candidates: Sequence[T],
        *,
        top_k: int | None = None,
    ) -> list[T]:
        """
        Rerank pre-fused candidates with the local cross-encoder while preserving
        original RRF/fusion scores and falling back cleanly on any load or
        inference failure.
        """
        candidate_list = list(candidates)
        if not candidate_list:
            return []

        if top_k is not None and int(top_k) < 1:
            return []

        limit = len(candidate_list) if top_k is None else int(top_k)
        if not query or not query.strip():
            return candidate_list[:limit]

        formatted_docs = [
            format_candidate_for_reranking(
                getattr(item, "document", ""),
                getattr(item, "metadata", None),
            )
            for item in candidate_list
        ]

        try:
            scores = self.score_pairs(query, formatted_docs)
        except Exception as exc:
            logger.warning(
                "Local cross-encoder reranking failed (model=%s, device=%s); "
                "falling back to original fused ranking: %s",
                self.model_name,
                self.device,
                exc,
            )
            return candidate_list[:limit]

        ranked_rows: list[tuple[tuple[Any, ...], int, Any, float]] = []
        for idx, (candidate, rerank_score) in enumerate(zip(candidate_list, scores)):
            meta = getattr(candidate, "metadata", {}) or {}
            file_path = str(meta.get("file_path") or "")
            start_line = int(meta.get("start_line") or 0)
            chunk_index = int(meta.get("chunk_index") or 0)
            chunk_id = str(getattr(candidate, "chunk_id", ""))
            original_hybrid = float(getattr(candidate, "hybrid_score", 0.0))

            sort_key = (
                -round(rerank_score, 12),
                -round(original_hybrid, 12),
                idx,
                file_path,
                start_line,
                chunk_index,
                chunk_id,
            )
            ranked_rows.append((sort_key, idx, candidate, rerank_score))

        ranked_rows.sort(key=lambda entry: entry[0])

        reranked: list[Any] = []
        for rank_idx, (_, _, candidate, rerank_score) in enumerate(
            ranked_rows[:limit],
            start=1,
        ):
            if is_dataclass(candidate):
                updated = replace(
                    candidate,
                    distance=logit_to_monotonic_distance(rerank_score),
                    rerank_score=float(rerank_score),
                    rerank_rank=rank_idx,
                )
                reranked.append(updated)
            else:
                reranked.append(candidate)
        return reranked
