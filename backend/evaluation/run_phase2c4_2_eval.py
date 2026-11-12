"""
Reproducible Phase 2C.4.2 File Detection & Targeted Retrieval Evaluation Runner.

Indexes a clean snapshot of `git-analyzer` into an ephemeral ChromaDB + temporary
SQLite BM25 store + temporary RepositoryProfile directory, using locally cached
`BAAI/bge-small-en-v1.5` (`BGE_QUERY_PREFIX_ENABLED=True`, `RERANKER_ENABLED=False`).

Evaluates `FileDetector` + `RAGService.ask()` (with only `llm_service.generate_answer`
stubbed locally) across 18 cases covering:
  - Explicit filenames & nested paths (including Next.js `[...nextauth]/route.ts`)
  - Multi-file queries & multi-file retrieval merging
  - Ambiguous basenames (`page.tsx`, `layout.tsx`)
  - Natural-language descriptions & symbol identifiers (negative controls + hybrid recall)
  - Missing files & unindexed 0-byte files (`backend/app/services/search/__init__.py`)
  - Frontend & backend targeted retrieval
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

BACKEND_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

import chromadb  # noqa: E402
from run_phase2c3_eval import (  # noqa: E402
    _get_peak_rss_mb,
    _percentile,
    _stage_clean_repo_snapshot,
)

from app.core.config import settings  # noqa: E402
from app.services.chunking.chunk_service import ChunkService  # noqa: E402
from app.services.embeddings.local_embedding_service import LocalEmbeddingService  # noqa: E402
from app.services.indexing.repo_profile_service import RepositoryProfileService  # noqa: E402
from app.services.indexing.repository_indexing_service import (  # noqa: E402
    persist_chunks_in_batches,
)
from app.services.parser.file_parser import FileParser  # noqa: E402
from app.services.rag.file_detector import normalize_repo_path  # noqa: E402
from app.services.rag.rag_service import RAGService, _collect_profile_files  # noqa: E402
from app.services.search.bm25_service import BM25IndexService  # noqa: E402
from app.services.search.hybrid_search_service import HybridSearchService  # noqa: E402
from app.services.search.semantic_search_service import SemanticSearchService  # noqa: E402
from app.services.vectorstore.chroma_service import ChromaService  # noqa: E402


def _classify_actual_status(
    *,
    report_resolved: list[str],
    report_ambiguous: dict[str, list[str]],
    report_unresolved: list[str],
    rag_response: dict[str, Any],
) -> str:
    answer_low = str(rag_response.get("answer") or "").lower()
    context_used = int(rag_response.get("context_used") or 0)

    if report_resolved and context_used > 0:
        return "resolved"
    if report_resolved and context_used == 0 and "no indexed chunks" in answer_low:
        return "unindexed_empty"
    if report_ambiguous and not report_resolved and context_used == 0:
        return "ambiguous"
    if report_unresolved and not report_resolved and context_used == 0:
        return "unresolved"
    if (
        not report_resolved
        and not report_ambiguous
        and not report_unresolved
    ):
        return "none"
    return "unexpected"


def _compute_set_prf(expected: set[str], predicted: set[str]) -> tuple[int, int, int]:
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    return tp, fp, fn


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2C.4.2 retrieval evaluation.")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).with_name("phase2c4_2_eval_dataset.json")),
        help="Path to Phase 2C.4.2 JSON evaluation dataset.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading embedding weights if not cached locally.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write structured JSON results.",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = dataset["questions"]
    repo_id: str = dataset["repository_id"]

    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    with tempfile.TemporaryDirectory(prefix="phase2c4_2_eval_") as tmp:
        tmp_path = Path(tmp)
        staged_repo = tmp_path / "repo"
        _stage_clean_repo_snapshot(staged_repo)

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

        chroma = ChromaService(
            collection_name="phase2c4_2_eval",
            upsert_batch_size=settings.VECTOR_UPSERT_BATCH_SIZE,
            client=chromadb.EphemeralClient(),
        )
        bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
        profile_svc = RepositoryProfileService(storage_dir=tmp_path / "profiles")

        file_parser = FileParser()
        discovery = file_parser.discover_files(str(staged_repo))
        chunk_service = ChunkService()
        chunk_res = chunk_service.create_chunks(
            str(staged_repo),
            repository_id=repo_id,
            discovery=discovery,
        )
        chunks = chunk_res["chunks"]
        repo_name = chunk_res["repository_name"]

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
        profile = profile_svc.generate_profile(
            str(staged_repo),
            repository_id=repo_id,
            discovery=discovery,
            chunks=chunks,
        )
        profile_svc.save_profile(profile)

        semantic = SemanticSearchService.__new__(SemanticSearchService)
        semantic.embedding_model = embedding_svc
        semantic.chroma = chroma

        hybrid = HybridSearchService(
            semantic_search=semantic,
            bm25_service=bm25,
            fusion_method=settings.HYBRID_FUSION_METHOD,
            rrf_k=settings.RRF_K,
            reranker_enabled=False,
        )
        rag = RAGService(search_service=hybrid, profile_service=profile_svc)
        rag.llm_service.generate_answer = MagicMock(return_value="mocked-eval-answer")

        indexed_only = sorted(hybrid.list_indexed_files(repo_id))
        combined_manifest = sorted(set(indexed_only) | set(_collect_profile_files(profile)))

        total_tp = 0
        total_fp = 0
        total_fn = 0
        resolution_matches = 0

        targeted_cases = 0
        targeted_full_hits = 0
        nl_and_symbol_cases = 0
        nl_recall_sum = 0.0
        nl_mrr_sum = 0.0
        negative_guard_cases = 0
        negative_guard_passed = 0

        latencies_ms: list[float] = []
        per_query: list[dict[str, Any]] = []

        for item in questions:
            qid = item["id"]
            query = item["query"]
            category = item["category"]
            expected_status = item["expected_resolution_status"]
            expected_detected = {normalize_repo_path(p) for p in item["expected_detected_files"]}
            expected_ambiguous = {
                k: sorted(normalize_repo_path(p) for p in v)
                for k, v in item["expected_ambiguous_candidates"].items()
            }
            expected_unresolved = sorted(
                normalize_repo_path(p) for p in item["expected_unresolved_files"]
            )
            relevant_map = {
                normalize_repo_path(k): int(v)
                for k, v in item["relevant_files"].items()
            }

            t0 = time.perf_counter()
            report_det = rag.file_detector.analyze(query, indexed_files=combined_manifest)
            rag_res = rag.ask(repo_id, query)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            predicted_detected = {normalize_repo_path(p) for p in report_det.resolved_files}
            tp, fp, fn = _compute_set_prf(expected_detected, predicted_detected)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            actual_status = _classify_actual_status(
                report_resolved=report_det.resolved_files,
                report_ambiguous=report_det.ambiguous_matches,
                report_unresolved=report_det.unresolved_files,
                rag_response=rag_res,
            )

            ambiguous_ok = True
            if expected_status == "ambiguous":
                actual_amb = {
                    k: sorted(normalize_repo_path(p) for p in v)
                    for k, v in report_det.ambiguous_matches.items()
                }
                ambiguous_ok = actual_amb == expected_ambiguous

            unresolved_ok = True
            if expected_status == "unresolved":
                actual_unres = sorted(normalize_repo_path(p) for p in report_det.unresolved_files)
                unresolved_ok = actual_unres == expected_unresolved

            status_ok = (
                actual_status == expected_status
                and predicted_detected == expected_detected
                and ambiguous_ok
                and unresolved_ok
            )
            if status_ok:
                resolution_matches += 1

            source_files: list[str] = []
            seen_sources: set[str] = set()
            for src in rag_res.get("sources") or []:
                fp = normalize_repo_path(str(src.get("file_path") or ""))
                if fp and fp not in seen_sources:
                    seen_sources.add(fp)
                    source_files.append(fp)

            retrieval_hit = False
            query_recall = 0.0
            query_mrr = 0.0

            if expected_status == "resolved":
                targeted_cases += 1
                retrieval_hit = (
                    all(fp in seen_sources for fp in relevant_map)
                    and int(rag_res.get("context_used") or 0) >= int(item["min_context_used"])
                )
                if retrieval_hit:
                    targeted_full_hits += 1
                query_recall = (
                    sum(1 for fp in relevant_map if fp in seen_sources) / max(1, len(relevant_map))
                )
                query_mrr = 1.0 if seen_sources & set(relevant_map) else 0.0
            elif expected_status in {"ambiguous", "unresolved", "unindexed_empty"}:
                negative_guard_cases += 1
                retrieval_hit = (
                    int(rag_res.get("context_used") or 0) == 0
                    and (rag_res.get("sources") or []) == []
                    and status_ok
                )
                if retrieval_hit:
                    negative_guard_passed += 1
            else:
                # Natural language / symbol identifier queries via hybrid search
                nl_and_symbol_cases += 1
                top5 = source_files[:5]
                hits_5 = sum(1 for fp in top5 if fp in relevant_map)
                query_recall = hits_5 / max(1, len(relevant_map))
                for rank, fp in enumerate(source_files, start=1):
                    if fp in relevant_map:
                        query_mrr = 1.0 / rank
                        break
                nl_recall_sum += query_recall
                nl_mrr_sum += query_mrr
                retrieval_hit = hits_5 > 0 and not report_det.resolved_files

            per_query.append(
                {
                    "id": qid,
                    "category": category,
                    "expected_status": expected_status,
                    "actual_status": actual_status,
                    "status_ok": status_ok,
                    "expected_detected_files": sorted(expected_detected),
                    "predicted_detected_files": sorted(predicted_detected),
                    "context_used": int(rag_res.get("context_used") or 0),
                    "source_files": source_files,
                    "retrieval_passed": retrieval_hit,
                    "recall": round(query_recall, 4),
                    "mrr": round(query_mrr, 4),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        summary = {
            "question_count": len(questions),
            "bge_query_prefix_enabled": settings.BGE_QUERY_PREFIX_ENABLED,
            "reranker_enabled": settings.RERANKER_ENABLED,
            "file_detection_precision": round(precision, 4),
            "file_detection_recall": round(recall, 4),
            "file_detection_f1": round(f1, 4),
            "file_detection_counts": {"tp": total_tp, "fp": total_fp, "fn": total_fn},
            "manifest_resolution_accuracy": round(resolution_matches / len(questions), 4),
            "targeted_retrieval_accuracy": round(
                targeted_full_hits / max(1, targeted_cases), 4
            ),
            "targeted_cases_passed": f"{targeted_full_hits}/{targeted_cases}",
            "guardrail_cases_passed": f"{negative_guard_passed}/{negative_guard_cases}",
            "nl_and_symbol_recall_at_5": round(
                nl_recall_sum / max(1, nl_and_symbol_cases), 4
            ),
            "nl_and_symbol_mrr": round(nl_mrr_sum / max(1, nl_and_symbol_cases), 4),
            "latency_mean_ms": round(statistics.mean(latencies_ms), 2),
            "latency_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
            "latency_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
            "peak_rss_mb": round(_get_peak_rss_mb() or 0.0, 2),
        }

        report = {
            "status": "COMPLETED",
            "dataset": dataset["dataset_name"],
            "indexing": {
                "discovered_files": len(discovery.files),
                "total_chunks": len(chunks),
                "stored": stored,
                "batches": batches_completed,
                "bm25_indexed": bm25.count_documents(repo_id),
                "manifest_files_count": len(combined_manifest),
            },
            "summary": summary,
            "per_query": per_query,
        }

        rendered = json.dumps(report, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
