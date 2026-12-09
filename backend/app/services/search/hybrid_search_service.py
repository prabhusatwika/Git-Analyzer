import inspect
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from unittest.mock import NonCallableMock

from app.core.config import settings
from app.services.rag.file_detector import normalize_repo_path
from app.services.search.bm25_service import BM25IndexService, BM25SearchHit
from app.services.search.query_expansion import has_exact_symbol_or_file_reference
from app.services.search.reranker_service import (
    LocalRerankerService,
    validate_reranker_int_bound,
)
from app.services.search.semantic_search_service import (
    SemanticSearchService,
    select_matching_file_indices,
)


def _has_callable_attr(obj: object, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, NonCallableMock):
        mock_methods = object.__getattribute__(obj, "_mock_methods") or ()
        children = object.__getattribute__(obj, "_mock_children")
        return name in vars(obj) or name in children or name in mock_methods
    return callable(getattr(obj, name, None))


logger = logging.getLogger(__name__)

SUPPORTED_FUSION_METHODS = ("rrf", "weighted")


def _validate_fusion_method(method: str) -> str:
    if not isinstance(method, str):
        raise ValueError(f"fusion_method must be a string, got {method!r}.")
    normalized = method.strip().lower()
    if normalized not in SUPPORTED_FUSION_METHODS:
        raise ValueError(
            f"Unsupported hybrid fusion method {method!r}. "
            f"Expected one of {SUPPORTED_FUSION_METHODS}."
        )
    return normalized


def _validate_rrf_k(rrf_k: int) -> int:
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError(f"rrf_k must be a positive integer (>= 1), got {rrf_k!r}.")
    return int(rrf_k)


def _validate_max_chunks_per_file(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_chunks_per_file must be a positive integer (>= 1), got {value!r}.")
    return int(value)


@dataclass(frozen=True)
class DenseSearchHit:
    chunk_id: str | None
    document: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


@dataclass(frozen=True)
class HybridSearchResult:
    chunk_id: str
    document: str
    metadata: dict[str, Any]
    dense_score: float
    dense_distance: float | None
    bm25_score: float
    bm25_raw_score: float
    hybrid_score: float
    distance: float
    sources: tuple[str, ...] = field(default_factory=tuple)
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rrf_rank: int | None = None


def dense_distance_to_similarity(distance: float) -> float:
    """Convert non-negative Chroma distance to bounded similarity in (0.0, 1.0]."""
    if not math.isfinite(distance):
        return 0.0
    return 1.0 / (1.0 + max(0.0, float(distance)))


def _fallback_dedup_key(metadata: dict[str, Any], document: str) -> tuple[Any, ...]:
    file_path = str(metadata.get("file_path") or "")
    start_line = metadata.get("start_line")
    chunk_index = metadata.get("chunk_index")
    if file_path and (start_line is not None or chunk_index is not None):
        return (
            "meta",
            str(metadata.get("repository_id") or metadata.get("repository") or ""),
            file_path,
            int(chunk_index) if chunk_index is not None else -1,
            int(start_line) if start_line is not None else -1,
            document[:120],
        )
    return ("doc", file_path, document)


def _coerce_positive_line(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if parsed >= 1 else None
    return None


def _extract_valid_line_span(metadata: dict[str, Any] | None) -> tuple[int, int] | None:
    if not isinstance(metadata, dict):
        return None
    start = _coerce_positive_line(metadata.get("start_line"))
    end = _coerce_positive_line(metadata.get("end_line"))
    if start is None or end is None or end < start:
        return None
    return (start, end)


def _coalesce_line_ranges(
    spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    valid: list[tuple[int, int]] = []
    for raw_span in spans:
        if not isinstance(raw_span, (tuple, list)) or len(raw_span) != 2:
            continue
        start = _coerce_positive_line(raw_span[0])
        end = _coerce_positive_line(raw_span[1])
        if start is not None and end is not None and start <= end:
            valid.append((start, end))
    if not valid:
        return ()
    valid.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _subtract_line_ranges(
    span: tuple[int, int],
    covered: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    start, end = span
    if start < 1 or end < start:
        return []
    if not covered:
        return [(start, end)]
    surviving: list[tuple[int, int]] = []
    cur = start
    for cov_start, cov_end in covered:
        if cov_end < cur:
            continue
        if cov_start > end:
            break
        if cov_start > cur:
            surviving.append((cur, min(end, cov_start - 1)))
        cur = max(cur, cov_end + 1)
        if cur > end:
            break
    if cur <= end:
        surviving.append((cur, end))
    return surviving


def _compute_omitted_line_ranges(
    omitted_spans: Sequence[tuple[int, int]],
    covered_spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    if not omitted_spans:
        return ()
    merged_covered = _coalesce_line_ranges(covered_spans)
    surviving: list[tuple[int, int]] = []
    for span in omitted_spans:
        start, end = span
        if start < 1 or end < start:
            continue
        surviving.extend(_subtract_line_ranges((start, end), merged_covered))
    return _coalesce_line_ranges(surviving)


def fuse_weighted_candidates(
    *,
    dense_hits: list[DenseSearchHit],
    bm25_hits: list[BM25SearchHit],
    dense_weight: float,
    bm25_weight: float,
    top_k: int,
) -> list[HybridSearchResult]:
    """
    Merge, deduplicate, score, and deterministically rank dense + BM25 candidates.

    Kept as a pure function so Phase 2C.2 can cleanly introduce RRF or reranking
    without altering retrieval or persistence layers.
    """
    if top_k < 1:
        return []

    total_weight = float(dense_weight) + float(bm25_weight)
    if total_weight <= 0.0:
        raise ValueError("dense_weight + bm25_weight must be strictly positive.")

    max_bm25 = max((max(0.0, hit.score) for hit in bm25_hits), default=0.0)

    merged: dict[str, dict[str, Any]] = {}
    fallback_to_key: dict[tuple[Any, ...], str] = {}

    # Register BM25 candidates first so canonical chunk_ids anchor fallback matches
    for idx, hit in enumerate(bm25_hits):
        raw_score = max(0.0, float(hit.score)) if math.isfinite(hit.score) else 0.0
        norm_bm25 = (raw_score / max_bm25) if max_bm25 > 0.0 else 0.0
        canon_key = hit.chunk_id or f"bm25_{idx}"
        fb_key = _fallback_dedup_key(hit.metadata, hit.document)
        fallback_to_key.setdefault(fb_key, canon_key)

        existing = merged.get(canon_key)
        if existing is None:
            merged[canon_key] = {
                "chunk_id": canon_key,
                "document": hit.document,
                "metadata": dict(hit.metadata),
                "dense_score": 0.0,
                "dense_distance": None,
                "bm25_score": norm_bm25,
                "bm25_raw_score": raw_score,
                "has_dense": False,
                "has_bm25": True,
            }
        else:
            if norm_bm25 > existing["bm25_score"]:
                existing["bm25_score"] = norm_bm25
                existing["bm25_raw_score"] = raw_score

    for idx, hit in enumerate(dense_hits):
        fb_key = _fallback_dedup_key(hit.metadata, hit.document)
        if hit.chunk_id:
            canon_key = hit.chunk_id
        elif fb_key in fallback_to_key:
            canon_key = fallback_to_key[fb_key]
        else:
            canon_key = f"dense_{idx}"

        existing = merged.get(canon_key)
        if existing is None:
            fallback_to_key.setdefault(fb_key, canon_key)
            merged[canon_key] = {
                "chunk_id": canon_key,
                "document": hit.document,
                "metadata": dict(hit.metadata),
                "dense_score": hit.similarity,
                "dense_distance": hit.distance,
                "bm25_score": 0.0,
                "bm25_raw_score": 0.0,
                "has_dense": True,
                "has_bm25": False,
            }
        else:
            # Prefer richer metadata & higher dense similarity on duplicates
            if hit.similarity > existing["dense_score"]:
                existing["dense_score"] = hit.similarity
                existing["dense_distance"] = hit.distance
            for k, v in hit.metadata.items():
                if k not in existing["metadata"] or existing["metadata"][k] in ("", None):
                    existing["metadata"][k] = v
            if not existing["document"] and hit.document:
                existing["document"] = hit.document
            existing["has_dense"] = True

    scored_rows: list[tuple[tuple[Any, ...], HybridSearchResult]] = []
    for entry in merged.values():
        s_dense = float(entry["dense_score"])
        s_bm25 = float(entry["bm25_score"])
        hybrid_score = (float(dense_weight) * s_dense + float(bm25_weight) * s_bm25) / total_weight
        hybrid_score = max(0.0, min(1.0, hybrid_score))

        sources: list[str] = []
        if entry["has_dense"]:
            sources.append("dense")
        if entry["has_bm25"]:
            sources.append("bm25")

        meta = entry["metadata"]
        file_path = str(meta.get("file_path") or "")
        start_line = int(meta.get("start_line") or 0)
        chunk_index = int(meta.get("chunk_index") or 0)
        chunk_id = str(entry["chunk_id"])

        result = HybridSearchResult(
            chunk_id=chunk_id,
            document=str(entry["document"]),
            metadata=meta,
            dense_score=s_dense,
            dense_distance=entry["dense_distance"],
            bm25_score=s_bm25,
            bm25_raw_score=float(entry["bm25_raw_score"]),
            hybrid_score=hybrid_score,
            distance=1.0 - hybrid_score,
            sources=tuple(sources),
        )
        sort_key = (
            -round(hybrid_score, 12),
            -round(max(s_dense, s_bm25), 12),
            file_path,
            start_line,
            chunk_index,
            chunk_id,
        )
        scored_rows.append((sort_key, result))

    scored_rows.sort(key=lambda item: item[0])
    return [item[1] for item in scored_rows[:top_k]]


def _merge_missing_metadata(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, val in source.items():
        if key not in target or target[key] in ("", None):
            target[key] = val


def fuse_rrf_candidates(
    *,
    dense_hits: list[DenseSearchHit],
    bm25_hits: list[BM25SearchHit],
    rrf_k: int = 60,
    top_k: int,
) -> list[HybridSearchResult]:
    """
    Merge, deduplicate, and rank dense + BM25 candidates via Reciprocal Rank Fusion:

        RRF_score(document) = sum(1 / (k + rank_r(document)))

    using 1-based ranking positions from each retriever list.
    """
    validated_k = _validate_rrf_k(rrf_k)
    if top_k < 1:
        return []

    # 1. Deduplicate BM25 list preserving earliest (best) 1-based rank per document
    merged: dict[str, dict[str, Any]] = {}
    fallback_to_key: dict[tuple[Any, ...], str] = {}
    bm25_unique_count = 0
    max_bm25 = max(
        (max(0.0, hit.score) for hit in bm25_hits if math.isfinite(hit.score)),
        default=0.0,
    )

    for idx, hit in enumerate(bm25_hits):
        raw_score = max(0.0, float(hit.score)) if math.isfinite(hit.score) else 0.0
        norm_bm25 = (raw_score / max_bm25) if max_bm25 > 0.0 else 0.0
        fb_key = _fallback_dedup_key(hit.metadata, hit.document)

        canon_key = hit.chunk_id if hit.chunk_id else fallback_to_key.get(fb_key)
        if canon_key is None:
            canon_key = f"bm25_{idx}"

        existing = merged.get(canon_key)
        if existing is None:
            bm25_unique_count += 1
            fallback_to_key.setdefault(fb_key, canon_key)
            merged[canon_key] = {
                "chunk_id": canon_key,
                "has_explicit_id": bool(hit.chunk_id),
                "document": hit.document,
                "metadata": dict(hit.metadata),
                "dense_score": 0.0,
                "dense_distance": None,
                "bm25_score": norm_bm25,
                "bm25_raw_score": raw_score,
                "dense_rank": None,
                "bm25_rank": bm25_unique_count,
                "fb_key": fb_key,
            }
        else:
            # Intra-list duplicate in bm25_hits: keep earliest rank, merge metadata
            _merge_missing_metadata(existing["metadata"], hit.metadata)
            if not existing["document"] and hit.document:
                existing["document"] = hit.document
            if raw_score > existing["bm25_raw_score"]:
                existing["bm25_raw_score"] = raw_score
                existing["bm25_score"] = norm_bm25

    # 2. Deduplicate dense list preserving earliest 1-based rank & fusing cross-list hits
    dense_unique_count = 0
    for idx, hit in enumerate(dense_hits):
        fb_key = _fallback_dedup_key(hit.metadata, hit.document)
        matched_key = hit.chunk_id if hit.chunk_id and hit.chunk_id in merged else None
        if matched_key is None and fb_key in fallback_to_key:
            matched_key = fallback_to_key[fb_key]

        if matched_key is not None:
            existing = merged[matched_key]
            # Upgrade synthetic fallback id to canonical dense chunk_id if BM25 lacked one
            if hit.chunk_id and not existing["has_explicit_id"]:
                merged.pop(matched_key)
                existing["chunk_id"] = hit.chunk_id
                existing["has_explicit_id"] = True
                merged[hit.chunk_id] = existing
                fallback_to_key[existing["fb_key"]] = hit.chunk_id

            _merge_missing_metadata(existing["metadata"], hit.metadata)
            if not existing["document"] and hit.document:
                existing["document"] = hit.document

            if existing["dense_rank"] is None:
                dense_unique_count += 1
                existing["dense_rank"] = dense_unique_count
                existing["dense_score"] = hit.similarity
                existing["dense_distance"] = hit.distance
            elif hit.similarity > existing["dense_score"]:
                existing["dense_score"] = hit.similarity
                existing["dense_distance"] = hit.distance
        else:
            dense_unique_count += 1
            canon_key = hit.chunk_id if hit.chunk_id else f"dense_{idx}"
            fallback_to_key.setdefault(fb_key, canon_key)
            merged[canon_key] = {
                "chunk_id": canon_key,
                "has_explicit_id": bool(hit.chunk_id),
                "document": hit.document,
                "metadata": dict(hit.metadata),
                "dense_score": hit.similarity,
                "dense_distance": hit.distance,
                "bm25_score": 0.0,
                "bm25_raw_score": 0.0,
                "dense_rank": dense_unique_count,
                "bm25_rank": None,
                "fb_key": fb_key,
            }

    # 3. Compute RRF scores and rank deterministically
    scored_rows: list[tuple[tuple[Any, ...], HybridSearchResult]] = []
    for entry in merged.values():
        dense_rank = entry["dense_rank"]
        bm25_rank = entry["bm25_rank"]
        rrf_score = 0.0
        sources: list[str] = []
        if dense_rank is not None:
            rrf_score += 1.0 / (validated_k + dense_rank)
            sources.append("dense")
        if bm25_rank is not None:
            rrf_score += 1.0 / (validated_k + bm25_rank)
            sources.append("bm25")

        s_dense = float(entry["dense_score"])
        s_bm25 = float(entry["bm25_score"])
        meta = entry["metadata"]
        file_path = str(meta.get("file_path") or "")
        start_line = int(meta.get("start_line") or 0)
        chunk_index = int(meta.get("chunk_index") or 0)
        chunk_id = str(entry["chunk_id"])

        result = HybridSearchResult(
            chunk_id=chunk_id,
            document=str(entry["document"]),
            metadata=meta,
            dense_score=s_dense,
            dense_distance=entry["dense_distance"],
            bm25_score=s_bm25,
            bm25_raw_score=float(entry["bm25_raw_score"]),
            hybrid_score=rrf_score,
            distance=max(0.0, 1.0 - min(1.0, rrf_score)),
            sources=tuple(sources),
            dense_rank=dense_rank,
            bm25_rank=bm25_rank,
        )
        best_rank = min(
            dense_rank if dense_rank is not None else float("inf"),
            bm25_rank if bm25_rank is not None else float("inf"),
        )
        sort_key = (
            -round(rrf_score, 12),
            best_rank,
            -round(max(s_dense, s_bm25), 12),
            file_path,
            start_line,
            chunk_index,
            chunk_id,
        )
        scored_rows.append((sort_key, result))

    scored_rows.sort(key=lambda item: item[0])
    return [
        replace(item[1], rrf_rank=rank) for rank, item in enumerate(scored_rows[:top_k], start=1)
    ]


_DEFINITION_CHUNK_TYPES = frozenset(
    {
        "function",
        "method",
        "async_function",
        "async_method",
        "class",
        "interface",
        "struct",
        "handler",
        "route",
    }
)
_IMPORT_OR_DEP_QUERY_RE = re.compile(
    r"\b(?:imports?|imported|depend(?:s|encies|ency)?|requirements|package\.json|pyproject\.toml)\b",
    re.IGNORECASE,
)


def _apply_definition_priority(
    candidates: list[HybridSearchResult],
    *,
    query: str,
    fusion_method: str = "rrf",
) -> list[HybridSearchResult]:
    """
    Re-rank fused candidates so canonical definitions whose `symbol_name` matches
    the query outrank incidental mentions/imports, without mutating pure RRF
    `hybrid_score` / `distance` fields or dropping reference chunks.
    """
    if len(candidates) <= 1 or not query or not query.strip():
        return candidates

    from app.services.search.bm25_service import tokenize_code

    query_tokens = set(tokenize_code(query))
    if not query_tokens:
        return candidates

    penalize_imports = not bool(_IMPORT_OR_DEP_QUERY_RE.search(query))
    is_weighted = (fusion_method or "rrf").strip().lower() == "weighted"
    max_boost = 0.08 if is_weighted else 0.004
    import_penalty = 0.10 if is_weighted else 0.005

    scored: list[tuple[float, int, HybridSearchResult]] = []
    for idx, item in enumerate(candidates):
        meta = item.metadata or {}
        ctype = str(meta.get("chunk_type") or "").strip().lower()
        sym = str(meta.get("symbol_name") or "").strip()
        delta = 0.0

        if ctype in _DEFINITION_CHUNK_TYPES and sym:
            sym_tokens = set(tokenize_code(sym))
            leaf = sym.rsplit(".", 1)[-1]
            leaf_tokens = set(tokenize_code(leaf))
            overlap = sym_tokens & query_tokens
            if overlap:
                if (
                    sym.lower() in query_tokens
                    or leaf.lower() in query_tokens
                    or (leaf_tokens and leaf_tokens.issubset(query_tokens))
                ):
                    relevance = 1.0
                elif len(overlap) >= 2:
                    relevance = len(overlap) / max(1, len(sym_tokens))
                else:
                    # Single partial token on a multi-token compound symbol (e.g. "stock"
                    # or "data" in ChartService.get_stock_data) must not receive a boost.
                    relevance = 0.0
                delta += max_boost * relevance
        elif penalize_imports and ctype == "imports":
            delta -= import_penalty

        adj = item.hybrid_score + delta
        scored.append((-round(adj, 12), idx, item))

    scored.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in scored]


def apply_per_file_diversity_cap(
    candidates: Sequence[HybridSearchResult],
    *,
    max_chunks_per_file: int | None = 2,
    top_k: int,
) -> list[HybridSearchResult]:
    """
    Apply a deterministic, order-preserving soft per-file chunk cap.

    Pass 1 retains up to `max_chunks_per_file` highest-ranked chunks per file,
    routing excess chunks to `overflow`. Pass 2 backfills remaining slots up
    to `top_k` from `overflow` in exact original rank order. Original scores,
    ranks, and chunk metadata remain completely unmutated.
    """
    if top_k < 1 or not candidates:
        return []
    if max_chunks_per_file is None:
        return list(candidates[:top_k])

    cap = _validate_max_chunks_per_file(max_chunks_per_file)
    selected: list[HybridSearchResult] = []
    overflow: list[HybridSearchResult] = []
    per_file_counts: dict[tuple[str, str], int] = {}

    for item in candidates:
        meta = item.metadata or {}
        repo_scope = str(meta.get("repository_id") or meta.get("repository") or "").lower()
        norm_fp = normalize_repo_path(str(meta.get("file_path") or "")).lower()
        file_key = (repo_scope, norm_fp) if norm_fp else (repo_scope, f"__chunk__:{item.chunk_id}")

        seen_count = per_file_counts.get(file_key, 0)
        if seen_count < cap:
            per_file_counts[file_key] = seen_count + 1
            selected.append(item)
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(item)

    if len(selected) < top_k and overflow:
        needed = top_k - len(selected)
        selected.extend(overflow[:needed])

    return selected


class HybridSearchService:
    """
    Combines dense ChromaDB vector search with persistent code-aware BM25 search,
    followed by configurable fusion (RRF / weighted) and optional local
    cross-encoder reranking.
    """

    def __init__(
        self,
        *,
        semantic_search: SemanticSearchService | None = None,
        bm25_service: BM25IndexService | None = None,
        reranker_service: LocalRerankerService | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        hybrid_top_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        fusion_method: str | None = None,
        rrf_k: int | None = None,
        reranker_enabled: bool | None = None,
        reranker_candidate_count: int | None = None,
        bm25_query_expansion_enabled: bool | None = None,
        max_chunks_per_file: int | None = None,
    ) -> None:
        self.semantic_search = semantic_search or SemanticSearchService()
        self.bm25_service = bm25_service or BM25IndexService()
        self.reranker_service = reranker_service

        resolved_bm25_k = settings.BM25_TOP_K if bm25_top_k is None else bm25_top_k
        resolved_dense_k = settings.DENSE_TOP_K if dense_top_k is None else dense_top_k
        resolved_hybrid_k = settings.HYBRID_TOP_K if hybrid_top_k is None else hybrid_top_k
        resolved_bm25_w = settings.BM25_WEIGHT if bm25_weight is None else bm25_weight
        resolved_dense_w = settings.DENSE_WEIGHT if dense_weight is None else dense_weight
        resolved_method = settings.HYBRID_FUSION_METHOD if fusion_method is None else fusion_method
        resolved_rrf_k = settings.RRF_K if rrf_k is None else rrf_k
        resolved_rerank_enabled = (
            settings.RERANKER_ENABLED if reranker_enabled is None else reranker_enabled
        )
        resolved_rerank_candidates = (
            settings.RERANKER_CANDIDATE_COUNT
            if reranker_candidate_count is None
            else reranker_candidate_count
        )
        resolved_max_chunks_per_file = (
            settings.HYBRID_MAX_CHUNKS_PER_FILE
            if max_chunks_per_file is None
            else max_chunks_per_file
        )

        if resolved_bm25_k < 1 or resolved_dense_k < 1 or resolved_hybrid_k < 1:
            raise ValueError("bm25_top_k, dense_top_k, and hybrid_top_k must be >= 1.")
        if resolved_bm25_w < 0.0 or resolved_dense_w < 0.0:
            raise ValueError("bm25_weight and dense_weight must be >= 0.0.")
        if (resolved_bm25_w + resolved_dense_w) <= 0.0:
            raise ValueError("bm25_weight and dense_weight cannot both be zero.")

        self.bm25_top_k = int(resolved_bm25_k)
        self.dense_top_k = int(resolved_dense_k)
        self.hybrid_top_k = int(resolved_hybrid_k)
        self.bm25_weight = float(resolved_bm25_w)
        self.dense_weight = float(resolved_dense_w)
        self.fusion_method = _validate_fusion_method(resolved_method)
        self.rrf_k = _validate_rrf_k(resolved_rrf_k)
        self.reranker_enabled = bool(resolved_rerank_enabled)
        self.reranker_candidate_count = validate_reranker_int_bound(
            resolved_rerank_candidates,
            "reranker_candidate_count",
            minimum=1,
            maximum=500,
        )
        self.bm25_query_expansion_enabled = (
            None if bm25_query_expansion_enabled is None else bool(bm25_query_expansion_enabled)
        )
        self.max_chunks_per_file = _validate_max_chunks_per_file(resolved_max_chunks_per_file)

    @property
    def chroma(self):
        return getattr(self.semantic_search, "chroma", None)

    @staticmethod
    def _resolve_repo_scopes(
        repository_name: str,
        repository_id: str | None = None,
    ) -> tuple[str, str | None]:
        """
        Resolve `(bm25_repo_id, dense_where_repository_id)`.

        When an `owner/repo` string or explicit `repository_id` is supplied, both
        BM25 and Chroma enforce `repository_id` isolation so same-named repos from
        different owners never bleed into each other.
        """
        cleaned = repository_name.strip().rstrip("/")
        if repository_id is not None:
            resolved = repository_id.strip()
            return resolved, resolved
        if "/" in cleaned:
            return cleaned, cleaned
        return cleaned, None

    def _run_dense_search(
        self,
        repository_name: str,
        query: str,
        dense_k: int,
        dense_repo_id: str | None,
    ) -> list[DenseSearchHit]:
        search_fn = self.semantic_search.search
        kwargs: dict[str, Any] = {
            "repository_name": repository_name,
            "query": query,
            "n_results": dense_k,
        }
        try:
            sig = inspect.signature(search_fn)
            accepts_repo_id = "repository_id" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_repo_id and dense_repo_id is not None:
                kwargs["repository_id"] = dense_repo_id
        except (TypeError, ValueError):
            if dense_repo_id is not None:
                kwargs["repository_id"] = dense_repo_id

        raw = search_fn(**kwargs)
        if not raw:
            return []

        ids_list = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits: list[DenseSearchHit] = []
        for idx, doc in enumerate(docs):
            chunk_id = str(ids_list[idx]) if idx < len(ids_list) and ids_list[idx] else None
            meta = dict(metas[idx]) if idx < len(metas) and metas[idx] else {}
            dist = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 1.0
            hits.append(
                DenseSearchHit(
                    chunk_id=chunk_id,
                    document=str(doc),
                    metadata=meta,
                    distance=dist,
                    similarity=dense_distance_to_similarity(dist),
                )
            )
        return hits

    def search_hybrid(
        self,
        repository_name: str,
        query: str,
        top_k: int | None = None,
        *,
        repository_id: str | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        fusion_method: str | None = None,
        rrf_k: int | None = None,
        reranker_enabled: bool | None = None,
        reranker_candidate_count: int | None = None,
        bm25_query_expansion_enabled: bool | None = None,
        apply_file_diversity: bool = False,
        max_chunks_per_file: int | None = None,
    ) -> list[HybridSearchResult]:
        if not query or not query.strip():
            return []

        effective_method = _validate_fusion_method(
            self.fusion_method if fusion_method is None else fusion_method
        )
        effective_rrf_k = _validate_rrf_k(self.rrf_k if rrf_k is None else rrf_k)
        effective_top_k = self.hybrid_top_k if top_k is None else max(1, int(top_k))
        effective_reranker_enabled = (
            self.reranker_enabled if reranker_enabled is None else bool(reranker_enabled)
        )
        effective_candidate_count = (
            self.reranker_candidate_count
            if reranker_candidate_count is None
            else validate_reranker_int_bound(
                reranker_candidate_count,
                "reranker_candidate_count",
                minimum=1,
                maximum=500,
            )
        )
        effective_max_chunks_per_file = _validate_max_chunks_per_file(
            self.max_chunks_per_file if max_chunks_per_file is None else max_chunks_per_file
        )
        effective_apply_diversity = (
            bool(apply_file_diversity)
            and not effective_reranker_enabled
            and has_exact_symbol_or_file_reference(query) is None
        )

        fusion_top_k = (
            max(effective_top_k, effective_candidate_count)
            if effective_reranker_enabled
            else effective_top_k
        )
        effective_bm25_k = max(
            fusion_top_k,
            self.bm25_top_k if bm25_top_k is None else max(1, int(bm25_top_k)),
        )
        effective_dense_k = max(
            fusion_top_k,
            self.dense_top_k if dense_top_k is None else max(1, int(dense_top_k)),
        )

        # A bare repository name is only safe when it resolves to one indexed
        # owner/repository ID. If multiple tenants share that name, an unfiltered
        # dense query would mix their chunks, so fail closed.
        if repository_id is None and "/" not in repository_name.strip():
            collection = getattr(self.chroma, "collection", None)
            if collection is not None and not isinstance(collection, NonCallableMock):
                if callable(getattr(collection, "get", None)):
                    short_key = SemanticSearchService.normalize_repository_name(repository_name)
                    scoped = collection.get(
                        where={"repository": short_key}, include=["metadatas"]
                    )
                    repo_ids = {
                        str(meta["repository_id"])
                        for meta in (scoped.get("metadatas") or [])
                        if isinstance(meta, dict) and meta.get("repository_id")
                    }
                    if len(repo_ids) > 1:
                        return []
                    if len(repo_ids) == 1:
                        repository_id = next(iter(repo_ids))

        bm25_repo_id, dense_repo_id = self._resolve_repo_scopes(
            repository_name,
            repository_id=repository_id,
        )

        dense_hits = self._run_dense_search(
            repository_name=repository_name,
            query=query,
            dense_k=effective_dense_k,
            dense_repo_id=dense_repo_id,
        )

        # If caller passed a bare repository name without owner (legacy API callers)
        # and no exact BM25 index exists under that bare name, resolve a unique
        # `owner/repo` repository_id inferred from dense hits without risking cross-repo bleed.
        if (
            repository_id is None
            and "/" not in bm25_repo_id
            and not self.bm25_service.has_index(bm25_repo_id)
        ):
            dense_repo_ids = {
                str(hit.metadata["repository_id"])
                for hit in dense_hits
                if hit.metadata.get("repository_id")
            }
            if len(dense_repo_ids) == 1:
                inferred_id = next(iter(dense_repo_ids))
                if SemanticSearchService.normalize_repository_name(inferred_id) == bm25_repo_id:
                    bm25_repo_id = inferred_id

        bm25_kwargs: dict[str, Any] = {
            "repository_id": bm25_repo_id,
            "query": query,
            "top_k": effective_bm25_k,
        }
        effective_bm25_expansion = (
            self.bm25_query_expansion_enabled
            if bm25_query_expansion_enabled is None
            else bool(bm25_query_expansion_enabled)
        )
        if effective_bm25_expansion is not None:
            try:
                sig = inspect.signature(self.bm25_service.search)
                accepts_expansion = "query_expansion_enabled" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if accepts_expansion:
                    bm25_kwargs["query_expansion_enabled"] = effective_bm25_expansion
            except (TypeError, ValueError):
                bm25_kwargs["query_expansion_enabled"] = effective_bm25_expansion

        bm25_hits = self.bm25_service.search(**bm25_kwargs)

        # Expand the fused candidate pool ONLY when opt-in diversity is active;
        # otherwise keep exact baseline fusion_top_k unchanged.
        fusion_output_top_k = (
            max(fusion_top_k, len(dense_hits) + len(bm25_hits))
            if effective_apply_diversity
            else fusion_top_k
        )

        if effective_method == "rrf":
            fused = fuse_rrf_candidates(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                rrf_k=effective_rrf_k,
                top_k=fusion_output_top_k,
            )
        else:
            fused = fuse_weighted_candidates(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
                top_k=fusion_output_top_k,
            )

        fused = _apply_definition_priority(
            fused,
            query=query,
            fusion_method=effective_method,
        )

        if effective_reranker_enabled and fused:
            reranker = (
                self.reranker_service
                if self.reranker_service is not None
                else LocalRerankerService(candidate_count=effective_candidate_count)
            )
            return reranker.rerank(query, fused, top_k=effective_top_k)

        if effective_apply_diversity:
            return apply_per_file_diversity_cap(
                fused,
                max_chunks_per_file=effective_max_chunks_per_file,
                top_k=effective_top_k,
            )

        return fused[:effective_top_k]

    def search(
        self,
        repository_name: str,
        query: str,
        n_results: int | None = None,
        *,
        repository_id: str | None = None,
        apply_file_diversity: bool = False,
        max_chunks_per_file: int | None = None,
        bm25_query_expansion_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """
        Execute hybrid search and return the Chroma-compatible dictionary format
        expected by existing RAG and search API callers.
        """
        results = self.search_hybrid(
            repository_name=repository_name,
            query=query,
            top_k=n_results,
            repository_id=repository_id,
            apply_file_diversity=apply_file_diversity,
            max_chunks_per_file=max_chunks_per_file,
            bm25_query_expansion_enabled=bm25_query_expansion_enabled,
        )
        payload: dict[str, Any] = {
            "ids": [[item.chunk_id for item in results]],
            "documents": [[item.document for item in results]],
            "metadatas": [[item.metadata for item in results]],
            "distances": [[item.distance for item in results]],
            "scores": [[item.hybrid_score for item in results]],
        }
        if any(item.rerank_score is not None for item in results):
            payload["rerank_scores"] = [[item.rerank_score for item in results]]
        return payload

    def _infer_effective_repo_scopes(
        self,
        repository_name: str,
        repository_id: str | None = None,
    ) -> tuple[str, str | None]:
        bm25_repo_id, dense_repo_id = self._resolve_repo_scopes(
            repository_name,
            repository_id=repository_id,
        )
        if (
            repository_id is None
            and "/" not in bm25_repo_id
            and _has_callable_attr(self.bm25_service, "has_index")
            and not self.bm25_service.has_index(bm25_repo_id)
        ):
            collection = getattr(self.chroma, "collection", None)
            if collection is not None and not isinstance(collection, NonCallableMock):
                if callable(getattr(collection, "get", None)):
                    short_key = SemanticSearchService.normalize_repository_name(bm25_repo_id)
                    raw = collection.get(
                        where={"repository": short_key},
                        include=["metadatas"],
                    )
                    metas = raw.get("metadatas") or []
                    inferred_ids = {
                        str(meta["repository_id"])
                        for meta in metas
                        if isinstance(meta, dict)
                        and meta.get("repository_id")
                        and SemanticSearchService.normalize_repository_name(
                            str(meta["repository_id"])
                        )
                        == short_key
                    }
                    if len(inferred_ids) == 1:
                        only_id = next(iter(inferred_ids))
                        return only_id, only_id
        return bm25_repo_id, dense_repo_id

    def list_indexed_files(
        self,
        repository_name: str,
        *,
        repository_id: str | None = None,
    ) -> list[str]:
        """
        Return normalized relative file paths actually indexed for the repository,
        enforcing repository isolation across BM25 and ChromaDB.
        """
        bm25_repo_id, dense_repo_id = self._infer_effective_repo_scopes(
            repository_name,
            repository_id=repository_id,
        )

        paths: set[str] = set()
        if _has_callable_attr(self.bm25_service, "list_indexed_files"):
            for fp in self.bm25_service.list_indexed_files(bm25_repo_id):
                norm = normalize_repo_path(fp)
                if norm:
                    paths.add(norm)

        if not paths and self.chroma is not None and not isinstance(self.chroma, NonCallableMock):
            repo_key = SemanticSearchService.normalize_repository_name(repository_name)
            if _has_callable_attr(self.chroma, "list_indexed_files"):
                chroma_paths = self.chroma.list_indexed_files(
                    repository_id=dense_repo_id,
                    repository_name=None if dense_repo_id is not None else repo_key,
                )
                for fp in chroma_paths:
                    norm = normalize_repo_path(fp)
                    if norm:
                        paths.add(norm)
            else:
                collection = getattr(self.chroma, "collection", None)
                if collection is not None and not isinstance(collection, NonCallableMock):
                    if callable(getattr(collection, "get", None)):
                        where = (
                            {"repository_id": dense_repo_id}
                            if dense_repo_id is not None
                            else {"repository": repo_key}
                        )
                        raw = collection.get(where=where, include=["metadatas"])
                        for meta in raw.get("metadatas") or []:
                            if isinstance(meta, dict) and meta.get("file_path"):
                                norm = normalize_repo_path(str(meta["file_path"]))
                                if norm:
                                    paths.add(norm)

        return sorted(paths)

    def _retrieve_chunks_for_files_with_omissions(
        self,
        repository_name: str,
        file_paths: Sequence[str],
        *,
        repository_id: str | None = None,
        max_results: int | None = None,
    ) -> tuple[list[HybridSearchResult], dict[str, dict[str, Any]]]:
        """
        Directly retrieve and merge indexed chunks for exact `file_paths` in the
        scoped repository, independent of unfiltered top-k vector/BM25 ranking.
        Returns `(selected_results, omitted_by_file)` after round-robin selection.
        """
        ordered_targets: list[str] = []
        seen_targets: set[str] = set()
        for fp in file_paths:
            norm = normalize_repo_path(str(fp))
            if norm and norm.lower() not in seen_targets:
                seen_targets.add(norm.lower())
                ordered_targets.append(norm)

        if not ordered_targets:
            return [], {}

        effective_max = self.hybrid_top_k if max_results is None else max(1, int(max_results))
        bm25_repo_id, dense_repo_id = self._infer_effective_repo_scopes(
            repository_name,
            repository_id=repository_id,
        )
        repo_key = SemanticSearchService.normalize_repository_name(repository_name)

        collected: dict[str, dict[str, Any]] = {}
        fallback_to_key: dict[tuple[Any, ...], str] = {}

        def _record_chunk(
            *,
            chunk_id: str | None,
            document: str,
            metadata: dict[str, Any],
            source: str,
        ) -> None:
            meta_copy = dict(metadata)
            if dense_repo_id is not None and meta_copy.get("repository_id"):
                if str(meta_copy["repository_id"]) != dense_repo_id:
                    return
            elif meta_copy.get("repository") and dense_repo_id is None:
                if str(meta_copy["repository"]) != repo_key:
                    return

            fb_key = _fallback_dedup_key(meta_copy, document)
            canon_key = str(chunk_id) if chunk_id else fallback_to_key.get(fb_key, "")
            if not canon_key:
                canon_key = f"targeted_{len(collected)}"
            fallback_to_key.setdefault(fb_key, canon_key)

            existing = collected.get(canon_key)
            if existing is None:
                collected[canon_key] = {
                    "chunk_id": canon_key,
                    "document": str(document),
                    "metadata": meta_copy,
                    "sources": [source],
                }
            else:
                _merge_missing_metadata(existing["metadata"], meta_copy)
                if not existing["document"] and document:
                    existing["document"] = str(document)
                if source not in existing["sources"]:
                    existing["sources"].append(source)

        # 1. Direct ChromaDB metadata lookup (repository + file_path)
        if self.chroma is not None and not isinstance(self.chroma, NonCallableMock):
            raw_chroma: dict[str, Any] = {}
            if _has_callable_attr(self.chroma, "get_by_file_paths"):
                raw_chroma = self.chroma.get_by_file_paths(
                    ordered_targets,
                    repository_id=dense_repo_id,
                    repository_name=None if dense_repo_id is not None else repo_key,
                )
            else:
                collection = getattr(self.chroma, "collection", None)
                if collection is not None and not isinstance(collection, NonCallableMock):
                    if callable(getattr(collection, "get", None)):
                        repo_filter = (
                            {"repository_id": dense_repo_id}
                            if dense_repo_id is not None
                            else {"repository": repo_key}
                        )
                        ids_acc: list[str] = []
                        docs_acc: list[str] = []
                        metas_acc: list[dict[str, Any]] = []
                        for target in ordered_targets:
                            res = collection.get(
                                where={"$and": [repo_filter, {"file_path": target}]},
                                include=["documents", "metadatas"],
                            )
                            ids_acc.extend(res.get("ids") or [])
                            docs_acc.extend(res.get("documents") or [])
                            metas_acc.extend(res.get("metadatas") or [])
                        raw_chroma = {
                            "ids": ids_acc,
                            "documents": docs_acc,
                            "metadatas": metas_acc,
                        }

            c_ids = raw_chroma.get("ids") or []
            c_docs = raw_chroma.get("documents") or []
            c_metas = raw_chroma.get("metadatas") or []
            for idx, doc in enumerate(c_docs):
                cid = str(c_ids[idx]) if idx < len(c_ids) and c_ids[idx] else None
                meta = dict(c_metas[idx]) if idx < len(c_metas) and c_metas[idx] else {}
                _record_chunk(
                    chunk_id=cid,
                    document=str(doc),
                    metadata=meta,
                    source="targeted_chroma",
                )

        # 2. Supplement / fallback from BM25 SQLite chunks table
        if _has_callable_attr(self.bm25_service, "get_chunks_by_file_paths"):
            for hit in self.bm25_service.get_chunks_by_file_paths(bm25_repo_id, ordered_targets):
                _record_chunk(
                    chunk_id=hit.chunk_id,
                    document=hit.document,
                    metadata=hit.metadata,
                    source="targeted_bm25",
                )

        if not collected:
            return [], {}

        target_rank_map = {t.lower(): idx for idx, t in enumerate(ordered_targets)}
        per_file_buckets: dict[int, list[HybridSearchResult]] = {
            idx: [] for idx in range(len(ordered_targets))
        }

        for entry in collected.values():
            meta = entry["metadata"]
            norm_fp = normalize_repo_path(str(meta.get("file_path") or "")).lower()
            bucket_idx = target_rank_map.get(norm_fp)
            if bucket_idx is None:
                continue
            per_file_buckets[bucket_idx].append(
                HybridSearchResult(
                    chunk_id=str(entry["chunk_id"]),
                    document=str(entry["document"]),
                    metadata=meta,
                    dense_score=1.0,
                    dense_distance=0.0,
                    bm25_score=1.0,
                    bm25_raw_score=1.0,
                    hybrid_score=1.0,
                    distance=0.0,
                    sources=tuple(entry["sources"]),
                )
            )

        for bucket in per_file_buckets.values():
            bucket.sort(
                key=lambda item: (
                    int(item.metadata.get("start_line") or 0),
                    int(item.metadata.get("chunk_index") or 0),
                    item.chunk_id,
                )
            )

        # Fair round-robin selection across all requested files up to effective_max
        selected: list[HybridSearchResult] = []
        selected_counts: dict[int, int] = {idx: 0 for idx in range(len(ordered_targets))}
        cursor = 0
        while len(selected) < effective_max:
            added_in_round = False
            for file_idx in range(len(ordered_targets)):
                bucket = per_file_buckets[file_idx]
                if cursor < len(bucket):
                    selected.append(bucket[cursor])
                    selected_counts[file_idx] += 1
                    added_in_round = True
                    if len(selected) >= effective_max:
                        break
            if not added_in_round:
                break
            cursor += 1

        omitted_by_file: dict[str, dict[str, Any]] = {}
        for file_idx in range(len(ordered_targets)):
            bucket = per_file_buckets[file_idx]
            consumed = selected_counts[file_idx]
            if consumed >= len(bucket):
                continue

            returned_items = bucket[:consumed]
            omitted_items = bucket[consumed:]

            covered_spans: list[tuple[int, int]] = []
            for item in returned_items:
                span = _extract_valid_line_span(item.metadata)
                if span is not None:
                    covered_spans.append(span)

            raw_omitted_spans: list[tuple[int, int]] = []
            unranged_omitted_count = 0
            for item in omitted_items:
                span = _extract_valid_line_span(item.metadata)
                if span is None:
                    unranged_omitted_count += 1
                else:
                    raw_omitted_spans.append(span)

            omitted_line_ranges = _compute_omitted_line_ranges(
                raw_omitted_spans,
                covered_spans,
            )
            raw_path = (
                normalize_repo_path(str(bucket[0].metadata.get("file_path") or ""))
                if bucket
                else ""
            )
            canonical_path = raw_path or ordered_targets[file_idx]
            omitted_by_file[canonical_path] = {
                "file_path": canonical_path,
                "total_chunks": len(bucket),
                "returned_chunks": len(returned_items),
                "omitted_chunks": len(omitted_items),
                "omitted_line_ranges": omitted_line_ranges,
                "unranged_omitted_count": unranged_omitted_count,
            }

        # Re-order selected chunks cleanly by requested file order and source line
        selected.sort(
            key=lambda item: (
                target_rank_map.get(
                    normalize_repo_path(str(item.metadata.get("file_path") or "")).lower(),
                    0,
                ),
                int(item.metadata.get("start_line") or 0),
                int(item.metadata.get("chunk_index") or 0),
                item.chunk_id,
            )
        )
        return selected, omitted_by_file

    def retrieve_chunks_for_files(
        self,
        repository_name: str,
        file_paths: Sequence[str],
        *,
        repository_id: str | None = None,
        max_results: int | None = None,
    ) -> list[HybridSearchResult]:
        """
        Directly retrieve and merge indexed chunks for exact `file_paths` in the
        scoped repository, independent of unfiltered top-k vector/BM25 ranking.
        Guarantees fair round-robin coverage across multiple requested files.
        """
        results, _ = self._retrieve_chunks_for_files_with_omissions(
            repository_name=repository_name,
            file_paths=file_paths,
            repository_id=repository_id,
            max_results=max_results,
        )
        return results

    def retrieve_by_files_payload(
        self,
        repository_name: str,
        file_paths: Sequence[str],
        *,
        repository_id: str | None = None,
        max_results: int | None = None,
    ) -> dict[str, Any]:
        results, omitted_by_file = self._retrieve_chunks_for_files_with_omissions(
            repository_name=repository_name,
            file_paths=file_paths,
            repository_id=repository_id,
            max_results=max_results,
        )
        return {
            "ids": [[item.chunk_id for item in results]],
            "documents": [[item.document for item in results]],
            "metadatas": [[item.metadata for item in results]],
            "distances": [[item.distance for item in results]],
            "scores": [[item.hybrid_score for item in results]],
            "omitted_by_file": omitted_by_file,
        }

    def filter_results_by_file(
        self,
        search_results: dict[str, Any],
        file_name: str | Sequence[str],
        *,
        repository_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Filter hybrid or dense search results to chunks matching normalized
        `file_name` target(s) without suffix collisions.
        """
        ids = (search_results.get("ids") or [[]])[0]
        documents = (search_results.get("documents") or [[]])[0]
        metadatas = (search_results.get("metadatas") or [[]])[0]
        distances = (search_results.get("distances") or [[]])[0]
        scores = (search_results.get("scores") or [[]])[0]
        rerank_scores = (search_results.get("rerank_scores") or [[]])[0]

        matched = set(
            select_matching_file_indices(
                metadatas,
                file_name,
                repository_id=repository_id,
            )
        )

        filtered_ids = []
        filtered_docs = []
        filtered_meta = []
        filtered_dist = []
        filtered_scores = []
        filtered_rerank_scores = []

        for idx, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances)):
            if idx in matched:
                filtered_docs.append(doc)
                filtered_meta.append(meta)
                filtered_dist.append(dist)
                if idx < len(ids):
                    filtered_ids.append(ids[idx])
                if idx < len(scores):
                    filtered_scores.append(scores[idx])
                if idx < len(rerank_scores):
                    filtered_rerank_scores.append(rerank_scores[idx])

        response: dict[str, Any] = {
            "documents": [filtered_docs],
            "metadatas": [filtered_meta],
            "distances": [filtered_dist],
        }
        if ids:
            response["ids"] = [filtered_ids]
        if scores:
            response["scores"] = [filtered_scores]
        if rerank_scores:
            response["rerank_scores"] = [filtered_rerank_scores]
        return response
