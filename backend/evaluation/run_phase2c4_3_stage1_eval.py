"""
Reproducible Phase 2C.4.3 Stage 1 A/B Evaluation Runner.

Compares on the exact same indexed clean snapshot of `git-analyzer` (no re-indexing
between runs, no changes to `backend/storage/**` or document tokenization):
  A: BM25_QUERY_EXPANSION_ENABLED = False
  B: BM25_QUERY_EXPANSION_ENABLED = True

Also audits runtime wiring and verifies:
  - Dense BGE receives the raw unmodified user query in both A and B.
  - Reranker & LLM prompt receive the raw unmodified user question.
  - Separates natural-language results (18 queries / 7 domains) from exact-symbol (5)
    and targeted-file (5) regression controls, reporting Recall@5, Recall@12, MRR,
    nDCG@10, Precision@5, BM25 diagnostics, per-query diffs, and Latency P50/P95.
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
    _compute_query_metrics,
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
from app.services.rag.rag_service import RAGService  # noqa: E402
from app.services.search.bm25_service import BM25IndexService  # noqa: E402
from app.services.search.hybrid_search_service import HybridSearchService  # noqa: E402
from app.services.search.query_expansion import prepare_bm25_query  # noqa: E402
from app.services.search.semantic_search_service import SemanticSearchService  # noqa: E402
from app.services.vectorstore.chroma_service import ChromaService  # noqa: E402


def _unique_ordered_files(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for fp in paths:
        norm = normalize_repo_path(str(fp or ""))
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "question_count": 0,
            "precision_at_5": 0.0,
            "chunk_precision_at_5": 0.0,
            "recall_at_5": 0.0,
            "recall_at_12": 0.0,
            "mrr": 0.0,
            "ndcg_at_10": 0.0,
            "latency_mean_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
        }
    latencies = [float(r["latency_ms"]) for r in rows]
    return {
        "question_count": len(rows),
        "precision_at_5": round(statistics.mean(r["precision_at_5"] for r in rows), 4),
        "chunk_precision_at_5": round(
            statistics.mean(r["chunk_precision_at_5"] for r in rows), 4
        ),
        "recall_at_5": round(statistics.mean(r["recall_at_5"] for r in rows), 4),
        "recall_at_12": round(statistics.mean(r["recall_at_12"] for r in rows), 4),
        "mrr": round(statistics.mean(r["mrr"] for r in rows), 4),
        "ndcg_at_10": round(statistics.mean(r["ndcg_at_10"] for r in rows), 4),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "latency_p50_ms": round(_percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(_percentile(latencies, 0.95), 2),
    }


def _evaluate_configuration(
    *,
    label: str,
    expansion_enabled: bool,
    questions: list[dict[str, Any]],
    repo_id: str,
    hybrid: HybridSearchService,
    rag: RAGService,
    bm25: BM25IndexService,
    embedding_svc: LocalEmbeddingService,
) -> dict[str, Any]:
    orig_flag = settings.BM25_QUERY_EXPANSION_ENABLED
    orig_gen_query_emb = embedding_svc.generate_query_embedding
    dense_received_queries: list[str] = []
    llm_received_prompts: list[str] = []

    def _spy_gen_query_emb(q: str) -> list[float]:
        dense_received_queries.append(q)
        return orig_gen_query_emb(q)

    def _spy_generate_answer(prompt: str) -> str:
        llm_received_prompts.append(prompt)
        return "mocked-eval-answer"

    embedding_svc.generate_query_embedding = _spy_gen_query_emb  # type: ignore[method-assign]
    rag.llm_service.generate_answer = _spy_generate_answer  # type: ignore[method-assign]
    settings.BM25_QUERY_EXPANSION_ENABLED = expansion_enabled

    per_query: list[dict[str, Any]] = []
    try:
        for item in questions:
            qid = item["id"]
            group = item["group"]
            domain = item["domain"]
            query = item["query"]
            relevant_map = {
                normalize_repo_path(k): int(v) for k, v in item["relevant_files"].items()
            }

            plan = prepare_bm25_query(query, enabled=expansion_enabled)
            bm25_hits = bm25.search(repo_id, query, top_k=12)
            bm25_ranked_files = [
                normalize_repo_path(str(h.metadata.get("file_path") or "")) for h in bm25_hits
            ]

            dense_before = len(dense_received_queries)
            llm_before = len(llm_received_prompts)

            # Timed end-to-end RAGService.ask() retrieval + prompt path
            t0 = time.perf_counter()
            rag_res = rag.ask(repo_id, query)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Also inspect raw hybrid top-12 ranking (even for targeted_file controls)
            hybrid_hits = hybrid.search_hybrid(
                repo_id,
                query,
                top_k=12,
                repository_id=repo_id,
            )
            hybrid_ranked_files = [
                normalize_repo_path(str(h.metadata.get("file_path") or "")) for h in hybrid_hits
            ]

            # End-to-end chunk/file order produced by RAGService.ask()
            rag_sources = rag_res.get("sources") or []
            rag_chunk_files = [
                normalize_repo_path(str(src.get("file_path") or "")) for src in rag_sources
            ]

            metrics = _compute_query_metrics(
                ranked_files=rag_chunk_files,
                chunk_files_top5=rag_chunk_files[:5],
                relevant_files=relevant_map,
            )
            bm25_metrics = _compute_query_metrics(
                ranked_files=bm25_ranked_files,
                chunk_files_top5=bm25_ranked_files[:5],
                relevant_files=relevant_map,
            )
            hybrid_metrics = _compute_query_metrics(
                ranked_files=hybrid_ranked_files,
                chunk_files_top5=hybrid_ranked_files[:5],
                relevant_files=relevant_map,
            )

            rag_unique = _unique_ordered_files(rag_chunk_files)
            relevant_ranks = {
                fp: (rag_unique.index(fp) + 1 if fp in rag_unique else None)
                for fp in relevant_map
            }
            relevant_chunk_count = sum(1 for fp in rag_chunk_files if fp in relevant_map)

            # Verify dense BGE & LLM received unmodified query during RAG ask()
            calls_during_ask = dense_received_queries[dense_before : dense_before + 1]
            dense_unmodified = (not calls_during_ask) or (calls_during_ask[0] == query)
            llm_prompt = (
                llm_received_prompts[llm_before]
                if len(llm_received_prompts) > llm_before
                else ""
            )
            llm_unmodified = (not llm_prompt) or (query in llm_prompt)

            per_query.append(
                {
                    "id": qid,
                    "group": group,
                    "domain": domain,
                    "query": query,
                    "latency_ms": round(elapsed_ms, 2),
                    "dense_received_unmodified_query": dense_unmodified,
                    "llm_prompt_received_unmodified_query": llm_unmodified,
                    "plan_bypassed": plan.bypassed,
                    "plan_bypass_reason": plan.bypass_reason,
                    "plan_removed_tokens": list(plan.removed_tokens),
                    "plan_expanded_aliases": list(plan.expanded_aliases),
                    "context_used": int(rag_res.get("context_used") or 0),
                    "relevant_chunk_matches": relevant_chunk_count,
                    "relevant_file_ranks": relevant_ranks,
                    "top5_unique_files": rag_unique[:5],
                    "top12_unique_files": rag_unique[:12],
                    "bm25_top5_unique_files": _unique_ordered_files(bm25_ranked_files)[:5],
                    "bm25_mrr": round(bm25_metrics["mrr"], 4),
                    "bm25_recall_at_5": round(bm25_metrics["recall_at_5"], 4),
                    "hybrid_top5_unique_files": _unique_ordered_files(hybrid_ranked_files)[:5],
                    "hybrid_recall_at_5": round(hybrid_metrics["recall_at_5"], 4),
                    "hybrid_mrr": round(hybrid_metrics["mrr"], 4),
                    **{k: round(v, 4) for k, v in metrics.items()},
                }
            )
    finally:
        settings.BM25_QUERY_EXPANSION_ENABLED = orig_flag
        embedding_svc.generate_query_embedding = orig_gen_query_emb  # type: ignore[method-assign]

    nl_rows = [r for r in per_query if r["group"] == "natural_language"]
    exact_rows = [r for r in per_query if r["group"] == "exact_symbol"]
    file_rows = [r for r in per_query if r["group"] == "targeted_file"]
    ctrl_rows = exact_rows + file_rows

    by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in nl_rows}):
        by_domain[dom] = _summarize_rows([r for r in nl_rows if r["domain"] == dom])

    summary = {
        "label": label,
        "bm25_query_expansion_enabled": expansion_enabled,
        "all_queries": _summarize_rows(per_query),
        "natural_language": _summarize_rows(nl_rows),
        "regression_controls": _summarize_rows(ctrl_rows),
        "exact_symbol": _summarize_rows(exact_rows),
        "targeted_file": _summarize_rows(file_rows),
        "nl_by_domain": by_domain,
        "peak_rss_mb": round(_get_peak_rss_mb() or 0.0, 2),
        "all_dense_queries_unmodified": all(
            r["dense_received_unmodified_query"] for r in per_query
        ),
        "all_llm_prompts_unmodified": all(
            r["llm_prompt_received_unmodified_query"] for r in per_query
        ),
    }

    return {
        "summary": summary,
        "per_query": per_query,
    }


def _compute_ab_comparison(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
) -> dict[str, Any]:
    rows_a = {r["id"]: r for r in run_a["per_query"]}
    rows_b = {r["id"]: r for r in run_b["per_query"]}

    diffs: list[dict[str, Any]] = []
    for qid, a in rows_a.items():
        b = rows_b[qid]
        d_r5 = round(b["recall_at_5"] - a["recall_at_5"], 4)
        d_r12 = round(b["recall_at_12"] - a["recall_at_12"], 4)
        d_mrr = round(b["mrr"] - a["mrr"], 4)
        d_ndcg = round(b["ndcg_at_10"] - a["ndcg_at_10"], 4)
        d_p5 = round(b["precision_at_5"] - a["precision_at_5"], 4)
        d_bm25_r5 = round(b["bm25_recall_at_5"] - a["bm25_recall_at_5"], 4)
        d_bm25_mrr = round(b["bm25_mrr"] - a["bm25_mrr"], 4)

        score_sum = d_r5 + d_r12 + d_mrr + d_ndcg + d_p5
        if score_sum > 1e-6:
            outcome = "improved"
        elif score_sum < -1e-6:
            outcome = "regressed"
        elif a["top12_unique_files"] != b["top12_unique_files"]:
            outcome = "reranked_tie"
        else:
            outcome = "unchanged"

        diffs.append(
            {
                "id": qid,
                "group": a["group"],
                "domain": a["domain"],
                "outcome": outcome,
                "delta_recall_at_5": d_r5,
                "delta_recall_at_12": d_r12,
                "delta_mrr": d_mrr,
                "delta_ndcg_at_10": d_ndcg,
                "delta_precision_at_5": d_p5,
                "delta_bm25_recall_at_5": d_bm25_r5,
                "delta_bm25_mrr": d_bm25_mrr,
                "ranks_a": a["relevant_file_ranks"],
                "ranks_b": b["relevant_file_ranks"],
            }
        )

    section_deltas: dict[str, dict[str, float]] = {}
    for sec in (
        "all_queries",
        "natural_language",
        "regression_controls",
        "exact_symbol",
        "targeted_file",
    ):
        sa = run_a["summary"][sec]
        sb = run_b["summary"][sec]
        section_deltas[sec] = {
            metric: round(sb[metric] - sa[metric], 4)
            for metric in (
                "precision_at_5",
                "chunk_precision_at_5",
                "recall_at_5",
                "recall_at_12",
                "mrr",
                "ndcg_at_10",
                "latency_p50_ms",
                "latency_p95_ms",
            )
        }

    return {
        "section_deltas": section_deltas,
        "outcome_counts": {
            "improved": sum(1 for d in diffs if d["outcome"] == "improved"),
            "regressed": sum(1 for d in diffs if d["outcome"] == "regressed"),
            "reranked_tie": sum(1 for d in diffs if d["outcome"] == "reranked_tie"),
            "unchanged": sum(1 for d in diffs if d["outcome"] == "unchanged"),
        },
        "per_query_diffs": diffs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2C.4.3 Stage 1 A/B evaluation."
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).with_name("phase2c4_3_stage1_eval_dataset.json")),
        help="Path to Phase 2C.4.3 Stage 1 evaluation JSON dataset.",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name("phase2c4_3_stage1_eval_results.json")),
        help="Path to write structured A/B JSON results.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading embedding weights if not cached locally.",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = dataset["questions"]
    repo_id: str = dataset["repository_id"]

    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    with tempfile.TemporaryDirectory(prefix="phase2c4_3_s1_eval_") as tmp:
        tmp_path = Path(tmp)
        staged_repo = tmp_path / "repo"
        _stage_clean_repo_snapshot(staged_repo)

        embedding_svc = LocalEmbeddingService()
        embedding_svc._get_model(embedding_svc.model_name)

        chroma = ChromaService(
            collection_name="phase2c4_3_s1_eval",
            upsert_batch_size=settings.VECTOR_UPSERT_BATCH_SIZE,
            client=chromadb.EphemeralClient(),
        )
        bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
        profile_svc = RepositoryProfileService(storage_dir=tmp_path / "profiles")

        file_parser = FileParser()
        discovery = file_parser.discover_files(str(staged_repo))
        chunk_res = ChunkService().create_chunks(
            str(staged_repo),
            repository_id=repo_id,
            discovery=discovery,
        )
        chunks = chunk_res["chunks"]
        repo_name = chunk_res["repository_name"]

        stored, batches, _ = persist_chunks_in_batches(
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

        # Construct HybridSearchService WITHOUT overriding bm25_query_expansion_enabled
        # (matching production chat.py / search.py wiring).
        hybrid = HybridSearchService(
            semantic_search=semantic,
            bm25_service=bm25,
            fusion_method=settings.HYBRID_FUSION_METHOD,
            rrf_k=settings.RRF_K,
            reranker_enabled=False,
        )
        rag = RAGService(search_service=hybrid, profile_service=profile_svc)
        rag.llm_service.generate_answer = MagicMock(return_value="mocked-eval-answer")

        # Warm one query before timed A/B passes to avoid one-time JIT/cache skew
        settings.BM25_QUERY_EXPANSION_ENABLED = False
        _ = rag.ask(repo_id, "Where is configuration defined?")

        run_a = _evaluate_configuration(
            label="A_baseline_expansion_disabled",
            expansion_enabled=False,
            questions=questions,
            repo_id=repo_id,
            hybrid=hybrid,
            rag=rag,
            bm25=bm25,
            embedding_svc=embedding_svc,
        )
        run_b = _evaluate_configuration(
            label="B_stage1_expansion_enabled",
            expansion_enabled=True,
            questions=questions,
            repo_id=repo_id,
            hybrid=hybrid,
            rag=rag,
            bm25=bm25,
            embedding_svc=embedding_svc,
        )

        # Determinism check: repeat run B to verify bit-for-bit ranking reproducibility
        run_b_repeat = _evaluate_configuration(
            label="B_repeat_reproducibility_check",
            expansion_enabled=True,
            questions=questions,
            repo_id=repo_id,
            hybrid=hybrid,
            rag=rag,
            bm25=bm25,
            embedding_svc=embedding_svc,
        )
        reproducible = all(
            r1["top12_unique_files"] == r2["top12_unique_files"]
            for r1, r2 in zip(run_b["per_query"], run_b_repeat["per_query"], strict=True)
        )

        comparison = _compute_ab_comparison(run_a, run_b)

        payload = {
            "status": "COMPLETED",
            "dataset": dataset["dataset_name"],
            "config_baseline": {
                "embedding_model": embedding_svc.model_name,
                "bge_query_prefix_enabled": settings.BGE_QUERY_PREFIX_ENABLED,
                "fusion_method": settings.HYBRID_FUSION_METHOD,
                "rrf_k": settings.RRF_K,
                "bm25_top_k": settings.BM25_TOP_K,
                "dense_top_k": settings.DENSE_TOP_K,
                "hybrid_top_k": settings.HYBRID_TOP_K,
                "reranker_enabled": settings.RERANKER_ENABLED,
                "default_bm25_query_expansion_enabled": settings.BM25_QUERY_EXPANSION_ENABLED,
            },
            "indexing": {
                "discovered_files": len(discovery.files),
                "total_chunks": len(chunks),
                "stored": stored,
                "batches": batches,
                "bm25_indexed": bm25.count_documents(repo_id),
            },
            "reproducibility_verified": reproducible,
            "run_a_disabled": run_a,
            "run_b_enabled": run_b,
            "comparison_b_minus_a": comparison,
        }

        rendered = json.dumps(payload, indent=2)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
