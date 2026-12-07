"""Opt-in live Ollama benchmark. Run from backend with the project's venv.

Examples:
  python scripts/run_live_rag_benchmark.py --suite acceptance --repeat 3
  python scripts/run_live_rag_benchmark.py --suite all25 --repeat 1 --output results.json

The JSON output contains raw run records and per-question latency/token summaries.
This is intentionally not a pytest test and is never run automatically.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import ollama

from app.services.embeddings.local_embedding_service import LocalEmbeddingService
from app.services.llm import llm_service as llm_module
from app.services.rag import rag_service as rag_module
from app.services.rag.rag_service import RAGService

ACCEPTANCE_QUESTIONS = [
    "Explain the folder structure of this repository.",
    "What are the important root-level files?",
    "Explain the purpose of the screens folder.",
    "Explain the overall architecture of this repository.",
    "How does authentication work across the application?",
]


def _summarize(values: list[float | int | None]) -> dict[str, float | int | None]:
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None, "stdev": None}
    return {
        "median": statistics.median(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "stdev": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
    }


def _timed(obj: Any, name: str, bucket: dict[str, float], key: str) -> None:
    original = getattr(obj, name, None)
    if not callable(original):
        return

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            bucket[key] = bucket.get(key, 0.0) + (time.perf_counter() - start) * 1000

    setattr(obj, name, wrapped)


def _load_25_questions() -> list[str]:
    test_file = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "test_phase11b_rag_performance_and_benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("phase11b_benchmark_dataset", test_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load benchmark dataset: {test_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return [item["question"] for item in module.BENCHMARK_25_DATASET]


def _ollama_info(model: str) -> dict[str, Any]:
    try:
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            version_response = client.get(f"{host}/api/version")
        version_response.raise_for_status()
        version = version_response.json().get("version")
        shown = ollama.show(model)
        model_info = getattr(shown, "model_info", None)
        if model_info is None and isinstance(shown, dict):
            model_info = shown.get("model_info")
        return {"version": version, "model_info": model_info}
    except Exception as exc:
        raise RuntimeError(
            f"Ollama is unavailable or model {model!r} is not installed: {exc}"
        ) from exc


def _run_question(question: str, repo: str, repo_id: str, repeat_index: int) -> dict[str, Any]:
    rag = RAGService()
    # Enforce the benchmark's provider/model regardless of app defaults.
    rag.llm_service.provider = "ollama"
    rag.llm_service.model = "llama3.2"
    stages: dict[str, float] = {}
    generated: dict[str, Any] = {"prompt": "", "output_tokens": None, "input_tokens": None}

    _timed(rag.question_classifier, "classify", stages, "classification_ms")
    _timed(rag.architecture_classifier, "classify", stages, "architecture_classification_ms")
    _timed(rag, "_resolve_file_detection", stages, "profile_resolution_ms")
    _timed(rag, "_run_hybrid_search", stages, "retrieval_ms")
    _timed(rag, "_format_directory_tree", stages, "context_construction_ms")

    original_pack = rag_module.pack_context

    def timed_pack(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original_pack(*args, **kwargs)
        finally:
            stages["context_construction_ms"] = stages.get("context_construction_ms", 0.0) + (
                time.perf_counter() - start
            ) * 1000

    rag_module.pack_context = timed_pack
    original_generate = rag.llm_service.generate_answer

    def capture_generate(prompt: str, max_tokens: int | None = None) -> str:
        generated["prompt"] = prompt
        generated["prompt_characters"] = len(prompt)
        generated["estimated_input_tokens"] = max(1, round(len(prompt) / 4))
        start = time.perf_counter()
        try:
            return original_generate(prompt, max_tokens=max_tokens)
        finally:
            stages["generation_ms"] = stages.get("generation_ms", 0.0) + (
                time.perf_counter() - start
            ) * 1000

    rag.llm_service.generate_answer = capture_generate
    original_chat = llm_module.chat
    response_metrics: dict[str, Any] = {}

    def capture_chat(**kwargs: Any) -> Any:
        result = original_chat(**kwargs)
        for key in ("prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration"):
            value = result.get(key) if isinstance(result, dict) else getattr(result, key, None)
            if value is not None:
                response_metrics[key] = value
        return result

    llm_module.chat = capture_chat
    started = time.perf_counter()
    try:
        response = rag.ask(repository_name=repo, repository_id=repo_id, question=question)
    finally:
        total_ms = (time.perf_counter() - started) * 1000
        llm_module.chat = original_chat
        rag_module.pack_context = original_pack

    output_tokens = response_metrics.get("eval_count")
    generation_seconds = response_metrics.get("eval_duration")
    tokens_per_second = (
        output_tokens / (generation_seconds / 1_000_000_000)
        if output_tokens and generation_seconds
        else None
    )
    return {
        "repeat": repeat_index,
        "question": question,
        "answer": response.get("answer", ""),
        "stages_ms": {
            "classification": stages.get("classification_ms", 0.0)
            + stages.get("architecture_classification_ms", 0.0),
            "profile_resolution": stages.get("profile_resolution_ms", 0.0),
            "retrieval": stages.get("retrieval_ms", 0.0),
            "context_construction": stages.get("context_construction_ms", 0.0),
            "generation": stages.get("generation_ms", 0.0),
            "total": total_ms,
        },
        "prompt_characters": generated.get("prompt_characters", 0),
        "estimated_input_tokens_chars_div_4": generated.get("estimated_input_tokens", 0),
        "generated_output_tokens": output_tokens,
        "tokens_per_second": tokens_per_second,
        "ollama_metrics": response_metrics,
        "context_used": response.get("context_used"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("acceptance", "all25"), default="acceptance")
    parser.add_argument("--repo", default="stock-price-prediction")
    parser.add_argument("--repo-id", default="prabhusatwika/stock-price-prediction")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/phase11c-live.json"))
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if args.repo_id.strip() == "":
        parser.error("--repo-id must be provided to keep retrieval scoped")

    model = "llama3.2"
    try:
        ollama_info = _ollama_info(model)
    except RuntimeError as exc:
        print(f"LIVE BENCHMARK NOT RUN: {exc}", file=sys.stderr)
        return 2

    try:
        # Check the real retrieval dependency before any LLM run so a missing
        # embedding model cannot produce a misleading partial benchmark.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        LocalEmbeddingService().generate_query_embedding("benchmark dependency preflight")
    except Exception as exc:
        print(
            "LIVE BENCHMARK NOT RUN: repository embedding model is unavailable; "
            f"retrieval could not be measured: {exc}",
            file=sys.stderr,
        )
        return 2

    questions = ACCEPTANCE_QUESTIONS if args.suite == "acceptance" else _load_25_questions()
    raw_runs = [
        _run_question(q, args.repo, args.repo_id, repeat)
        for repeat in range(1, args.repeat + 1)
        for q in questions
    ]
    summaries = []
    for question in questions:
        matching = [r for r in raw_runs if r["question"] == question]
        summaries.append(
            {
                "question": question,
                "latency_ms": {
                    key: _summarize([r["stages_ms"][key] for r in matching])
                    for key in matching[0]["stages_ms"]
                },
                "generated_output_tokens": _summarize(
                    [r["generated_output_tokens"] for r in matching]
                ),
                "tokens_per_second": _summarize([r["tokens_per_second"] for r in matching]),
            }
        )
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "suite": args.suite,
        "repository": {"name": args.repo, "id": args.repo_id},
        "model": {"name": model, **ollama_info},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "ollama_host_configured": bool(os.environ.get("OLLAMA_HOST")),
        },
        "methodology": {
            "repeat_count": args.repeat,
            "input_token_estimate": "round(prompt_characters / 4); approximate only",
            "output_tokens": "Ollama eval_count when returned; null otherwise",
            "stage_timings": "wall-clock instrumentation around RAG stages",
        },
        "raw_runs": raw_runs,
        "summaries": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(raw_runs)} live runs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
