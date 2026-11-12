"""
Reproducible Phase 2C.3 A/B Retrieval Evaluation Runner.

Compares:
  A. Phase 2C.2 RRF without cross-encoder reranking (RERANKER_ENABLED=False)
  B. RRF + cross-encoder/ms-marco-MiniLM-L-6-v2 reranking (RERANKER_ENABLED=True)

Indexes the clean `git-analyzer` codebase (excluding `backend/storage` and
`backend/evaluation`) into an isolated ephemeral ChromaDB + temporary BM25 store.
If cross-encoder weights are not cached locally / cannot be loaded, Configuration B
is cleanly recorded as PENDING without fabricating metrics.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import chromadb  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.services.chunking.chunk_service import ChunkService  # noqa: E402
from app.services.embeddings.local_embedding_service import LocalEmbeddingService  # noqa: E402
from app.services.indexing.repository_indexing_service import (  # noqa: E402
    persist_chunks_in_batches,
)
from app.services.search.bm25_service import BM25IndexService  # noqa: E402
from app.services.search.hybrid_search_service import HybridSearchService  # noqa: E402
from app.services.search.reranker_service import (  # noqa: E402
    LocalRerankerService,
    clear_reranker_cache,
)
from app.services.search.semantic_search_service import SemanticSearchService  # noqa: E402
from app.services.vectorstore.chroma_service import ChromaService  # noqa: E402


def _get_peak_rss_mb() -> float | None:
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = ctypes.c_void_p
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        get_mem.restype = ctypes.c_bool
        handle = get_proc()
        if get_mem(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0
    except Exception:
        return None


def _stage_clean_repo_snapshot(dest_root: Path) -> None:
    """Copy clean git-analyzer source trees without clones, storage, or eval files."""
    copy_dirs = [
        ("backend/app", "backend/app"),
        ("frontend/src", "frontend/src"),
        ("infrastructure", "infrastructure"),
    ]
    copy_files = [
        "backend/pyproject.toml",
        "backend/requirements.txt",
        "frontend/package.json",
        "README.md",
    ]
    ignore = shutil.ignore_patterns(
        "__pycache__",
        ".pytest_cache",
        ".next",
        "node_modules",
        ".venv",
        "*.pyc",
    )
    for src_rel, dst_rel in copy_dirs:
        src = REPO_ROOT / src_rel
        if src.exists():
            shutil.copytree(src, dest_root / dst_rel, ignore=ignore)
    for file_rel in copy_files:
        src = REPO_ROOT / file_rel
        if src.exists():
            dst = dest_root / file_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _compute_query_metrics(
    ranked_files: list[str],
    chunk_files_top5: list[str],
    relevant_files: dict[str, int],
) -> dict[str, float]:
    # Unique files in first-seen rank order (avoid inflating Recall/nDCG on duplicate chunks)
    unique_files: list[str] = []
    seen: set[str] = set()
    for fp in ranked_files:
        norm = fp.replace("\\", "/")
        if norm not in seen:
            seen.add(norm)
            unique_files.append(norm)

    rel_norm = {k.replace("\\", "/"): int(v) for k, v in relevant_files.items()}
    total_rel = max(1, len(rel_norm))

    top5_unique = unique_files[:5]
    top12_unique = unique_files[:12]

    hits_at_5 = sum(1 for fp in top5_unique if fp in rel_norm)
    hits_at_12 = sum(1 for fp in top12_unique if fp in rel_norm)

    precision_at_5_unique = hits_at_5 / 5.0
    chunk_prec_at_5 = (
        sum(1 for fp in chunk_files_top5[:5] if fp.replace("\\", "/") in rel_norm) / 5.0
    )
    recall_at_5 = hits_at_5 / total_rel
    recall_at_12 = hits_at_12 / total_rel

    mrr = 0.0
    for idx, fp in enumerate(unique_files, start=1):
        if fp in rel_norm:
            mrr = 1.0 / idx
            break

    dcg = 0.0
    for idx, fp in enumerate(unique_files[:10], start=1):
        gain = rel_norm.get(fp, 0)
        if gain > 0:
            dcg += ((2**gain) - 1) / math.log2(idx + 1)

    ideal_gains = sorted(rel_norm.values(), reverse=True)[:10]
    idcg = sum(((2**g) - 1) / math.log2(idx + 1) for idx, g in enumerate(ideal_gains, start=1))
    ndcg_at_10 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "precision_at_5": precision_at_5_unique,
        "chunk_precision_at_5": chunk_prec_at_5,
        "recall_at_5": recall_at_5,
        "recall_at_12": recall_at_12,
        "mrr": mrr,
        "ndcg_at_10": ndcg_at_10,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _summarize_per_query(
    per_query: list[dict[str, Any]],
    *,
    latencies_ms: list[float],
    rerank_only_latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "question_count": len(per_query),
        "precision_at_5": round(statistics.mean(q["precision_at_5"] for q in per_query), 4),
        "chunk_precision_at_5": round(
            statistics.mean(q["chunk_precision_at_5"] for q in per_query), 4
        ),
        "recall_at_5": round(statistics.mean(q["recall_at_5"] for q in per_query), 4),
        "recall_at_12": round(statistics.mean(q["recall_at_12"] for q in per_query), 4),
        "mrr": round(statistics.mean(q["mrr"] for q in per_query), 4),
        "ndcg_at_10": round(statistics.mean(q["ndcg_at_10"] for q in per_query), 4),
        "latency_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
        "peak_rss_mb": round(_get_peak_rss_mb() or 0.0, 2),
    }
    if rerank_only_latencies_ms:
        summary["rerank_only_p50_ms"] = round(_percentile(rerank_only_latencies_ms, 0.50), 2)
        summary["rerank_only_p95_ms"] = round(_percentile(rerank_only_latencies_ms, 0.95), 2)
    return summary


def _summarize_categories(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    exact_rows = [
        row for row in per_query if row["category"] in {"exact_symbol", "definition"}
    ]
    nl_rows = [
        row for row in per_query if row["category"] not in {"exact_symbol", "definition"}
    ]
    return {
        "exact_symbol_and_definition_q01_q06": _summarize_per_query(
            exact_rows,
            latencies_ms=[row["latency_ms"] for row in exact_rows],
        ),
        "natural_language_q07_q20": _summarize_per_query(
            nl_rows,
            latencies_ms=[row["latency_ms"] for row in nl_rows],
        ),
    }


def _evaluate_dense_mode(
    *,
    semantic: SemanticSearchService,
    questions: list[dict[str, Any]],
    repository_id: str,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    for item in questions:
        t0 = time.perf_counter()
        raw = semantic.search(
            repository_id,
            item["query"],
            n_results=12,
            repository_id=repository_id,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        metas = (raw.get("metadatas") or [[]])[0]
        ranked_files = [str(meta.get("file_path") or "") for meta in metas]
        metrics = _compute_query_metrics(
            ranked_files=ranked_files,
            chunk_files_top5=ranked_files[:5],
            relevant_files=item["relevant_files"],
        )
        per_query.append(
            {
                "id": item["id"],
                "category": item["category"],
                "latency_ms": round(elapsed_ms, 2),
                "top5_files": ranked_files[:5],
                **metrics,
            }
        )

    return {
        "summary": _summarize_per_query(per_query, latencies_ms=latencies_ms),
        "by_group": _summarize_categories(per_query),
        "per_query": per_query,
    }


def _evaluate_mode(
    *,
    hybrid: HybridSearchService,
    questions: list[dict[str, Any]],
    repository_id: str,
    reranker_enabled: bool,
    reranker: LocalRerankerService | None = None,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    rerank_only_latencies_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    orig_rerank = None
    if reranker_enabled and reranker is not None:
        orig_rerank = reranker.rerank

        def _timed_rerank(*args: Any, **kwargs: Any):
            rt0 = time.perf_counter()
            out = orig_rerank(*args, **kwargs)
            rerank_only_latencies_ms.append((time.perf_counter() - rt0) * 1000.0)
            return out

        reranker.rerank = _timed_rerank  # type: ignore[method-assign]

    try:
        for item in questions:
            t0 = time.perf_counter()
            results = hybrid.search_hybrid(
                repository_id,
                item["query"],
                top_k=12,
                repository_id=repository_id,
                reranker_enabled=reranker_enabled,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            ranked_files = [str(r.metadata.get("file_path") or "") for r in results]
            metrics = _compute_query_metrics(
                ranked_files=ranked_files,
                chunk_files_top5=ranked_files[:5],
                relevant_files=item["relevant_files"],
            )
            per_query.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "latency_ms": round(elapsed_ms, 2),
                    "top5_files": ranked_files[:5],
                    **metrics,
                }
            )
    finally:
        if reranker is not None and orig_rerank is not None:
            reranker.rerank = orig_rerank  # type: ignore[method-assign]

    return {
        "summary": _summarize_per_query(
            per_query,
            latencies_ms=latencies_ms,
            rerank_only_latencies_ms=rerank_only_latencies_ms,
        ),
        "by_group": _summarize_categories(per_query),
        "per_query": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2C A/B retrieval evaluation.")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).with_name("phase2c3_eval_dataset.json")),
        help="Path to 20-question JSON dataset.",
    )
    parser.add_argument(
        "--mode",
        choices=("reranker", "query-prefix"),
        default="reranker",
        help=(
            "Evaluation mode: 'reranker' compares Phase 2C.3 RRF vs RRF+Reranker; "
            "'query-prefix' compares Dense & Hybrid RRF with/without BGE query prefix."
        ),
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading reranker weights if not cached locally.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write structured JSON results.",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = dataset["questions"]
    repo_id = dataset["repository_id"]

    with tempfile.TemporaryDirectory(prefix="phase2c3_eval_") as tmp:
        tmp_path = Path(tmp)
        staged_repo = tmp_path / "repo"
        _stage_clean_repo_snapshot(staged_repo)

        chroma = ChromaService(
            collection_name="phase2c3_eval",
            upsert_batch_size=settings.VECTOR_UPSERT_BATCH_SIZE,
            client=chromadb.EphemeralClient(),
        )
        bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")

        if not args.allow_download:
            import os

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        print(
            f"[eval] Loading embedding model ({settings.EMBEDDING_BATCH_SIZE} batch)...",
            file=sys.stderr,
            flush=True,
        )
        try:
            embedding_svc = LocalEmbeddingService()
            embedding_svc._get_model(embedding_svc.model_name)
        except Exception as exc:
            report = {
                "status": "PENDING_EMBEDDING_UNAVAILABLE",
                "reason": str(exc),
                "dataset": dataset["dataset_name"],
                "question_count": len(questions),
            }
            print(json.dumps(report, indent=2))
            return 0

        chunk_service = ChunkService()
        print("[eval] Chunking & indexing git-analyzer snapshot...", file=sys.stderr, flush=True)
        chunk_res = chunk_service.create_chunks(str(staged_repo), repository_id=repo_id)
        chunks = chunk_res["chunks"]
        repo_name = chunk_res["repository_name"]
        print(
            f"[eval] Embedding {len(chunks)} chunks (batch={settings.EMBEDDING_BATCH_SIZE})...",
            file=sys.stderr,
            flush=True,
        )
        stored, batches_completed, _ = persist_chunks_in_batches(
            chunks=chunks,
            repository_name=repo_name,
            repository_id=repo_id,
            embedding_model=embedding_svc,
            chroma_service=chroma,
            embedding_batch_size=settings.EMBEDDING_BATCH_SIZE,
            vector_upsert_batch_size=settings.VECTOR_UPSERT_BATCH_SIZE,
        )
        bm25.build_index(
            repository_id=repo_id,
            repository_name=repo_name,
            chunks=chunks,
        )
        index_stats = {
            "total_chunks": len(chunks),
            "stored": stored,
            "batches": batches_completed,
            "bm25_indexed": bm25.count_documents(repo_id),
        }
        print(
            f"[eval] Indexed {stored} chunks; running Mode A baseline...",
            file=sys.stderr,
            flush=True,
        )

        semantic = SemanticSearchService.__new__(SemanticSearchService)
        semantic.embedding_model = embedding_svc
        semantic.chroma = chroma

        hybrid = HybridSearchService(
            semantic_search=semantic,
            bm25_service=bm25,
            fusion_method="rrf",
            rrf_k=settings.RRF_K,
            reranker_enabled=False,
        )

        if args.mode == "query-prefix":
            orig_prefix_flag = settings.BGE_QUERY_PREFIX_ENABLED
            try:
                settings.BGE_QUERY_PREFIX_ENABLED = False
                dense_no_prefix = _evaluate_dense_mode(
                    semantic=semantic,
                    questions=questions,
                    repository_id=repo_id,
                )
                hybrid_no_prefix = _evaluate_mode(
                    hybrid=hybrid,
                    questions=questions,
                    repository_id=repo_id,
                    reranker_enabled=False,
                )

                settings.BGE_QUERY_PREFIX_ENABLED = True
                dense_with_prefix = _evaluate_dense_mode(
                    semantic=semantic,
                    questions=questions,
                    repository_id=repo_id,
                )
                hybrid_with_prefix = _evaluate_mode(
                    hybrid=hybrid,
                    questions=questions,
                    repository_id=repo_id,
                    reranker_enabled=False,
                )
            finally:
                settings.BGE_QUERY_PREFIX_ENABLED = orig_prefix_flag

            report = {
                "status": "COMPLETED",
                "mode": "query-prefix",
                "dataset": dataset["dataset_name"],
                "question_count": len(questions),
                "bge_query_prefix": settings.BGE_QUERY_PREFIX,
                "indexing": index_stats,
                "configurations": {
                    "A_dense_only_no_prefix": {
                        "summary": dense_no_prefix["summary"],
                        "by_group": dense_no_prefix["by_group"],
                    },
                    "B_dense_only_with_prefix": {
                        "summary": dense_with_prefix["summary"],
                        "by_group": dense_with_prefix["by_group"],
                    },
                    "C_hybrid_rrf_no_prefix": {
                        "summary": hybrid_no_prefix["summary"],
                        "by_group": hybrid_no_prefix["by_group"],
                    },
                    "D_hybrid_rrf_with_prefix": {
                        "summary": hybrid_with_prefix["summary"],
                        "by_group": hybrid_with_prefix["by_group"],
                    },
                },
                "per_query": {
                    "A_dense_only_no_prefix": dense_no_prefix["per_query"],
                    "B_dense_only_with_prefix": dense_with_prefix["per_query"],
                    "C_hybrid_rrf_no_prefix": hybrid_no_prefix["per_query"],
                    "D_hybrid_rrf_with_prefix": hybrid_with_prefix["per_query"],
                },
            }
            rendered = json.dumps(report, indent=2)
            if args.output:
                Path(args.output).write_text(rendered, encoding="utf-8")
            print(rendered)
            return 0

        baseline_res = _evaluate_mode(
            hybrid=hybrid,
            questions=questions,
            repository_id=repo_id,
            reranker_enabled=False,
        )

        # Check / load reranker model for Mode B
        clear_reranker_cache()
        reranker = LocalRerankerService(local_files_only=not args.allow_download)
        try:
            reranker._get_model(
                reranker.model_name,
                device=reranker.device,
                max_length=reranker.max_length,
                local_files_only=reranker.local_files_only,
            )
            rerank_available = True
            rerank_error = None
        except Exception as exc:
            rerank_available = False
            rerank_error = str(exc)

        if rerank_available:
            hybrid_rerank = HybridSearchService(
                semantic_search=semantic,
                bm25_service=bm25,
                reranker_service=reranker,
                fusion_method="rrf",
                rrf_k=settings.RRF_K,
                reranker_enabled=True,
            )
            treatment_res = _evaluate_mode(
                hybrid=hybrid_rerank,
                questions=questions,
                repository_id=repo_id,
                reranker_enabled=True,
                reranker=reranker,
            )
            status = "COMPLETED"
        else:
            treatment_res = {
                "status": "PENDING",
                "reason": (
                    f"Cross-encoder model {reranker.model_name!r} unavailable locally "
                    f"without download ({rerank_error})."
                ),
            }
            status = "PARTIAL_BASELINE_ONLY_RERANKER_PENDING"

        report = {
            "status": status,
            "dataset": dataset["dataset_name"],
            "question_count": len(questions),
            "indexing": index_stats,
            "mode_a_rrf_baseline": baseline_res["summary"],
            "mode_b_rrf_plus_reranker": (
                treatment_res["summary"] if rerank_available else treatment_res
            ),
        }

        rendered = json.dumps(report, indent=2)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
