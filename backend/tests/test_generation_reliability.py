import textwrap
from unittest.mock import MagicMock

from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag.citation_verifier import (
    CitationValiditySummaryStatus,
    verify_citations,
)
from app.services.rag.code_fact_extractor import (
    extract_code_facts,
    format_architecture_fallback,
)
from app.services.rag.context_packer import PackedContextResult, PackedContextUnit
from app.services.rag.evidence_filter import filter_and_prioritize_evidence
from app.services.rag.rag_service import RAGService


def test_architecture_evidence_filter_drops_stubs_and_caps_candidates():
    ids = [
        "readme_stub",
        "gitignore",
        "layout_imports",
        "main_imports",
        "main_app",
        "hero_fetch",
        "stock_router",
        "pred_ml",
        "market_svc",
        "landing_ui",
        "mock_data",
        "reqs",
        "pkg_json",
        "extra_1",
        "extra_2",
    ]
    docs = [
        "# Stock App",
        "node_modules/",
        "import React from 'react';",
        "from fastapi import FastAPI",
        "def create_app():\n    app.include_router(stock.router, prefix='/stock')",
        "const res = await fetch('http://localhost:8000/stock/X/prediction');",
        "@router.get('/{ticker}/prediction')\nasync def get_prediction(): pass",
        "model = RandomForestRegressor()\nmodel.fit(X, y)",
        "def fetch_history_sync(self, ticker): pass",
        "export function LandingFeatures() { return <div/>; }",
        "export const MOCK = [];",
        "fastapi>=0.115.0",
        '{"name": "fe"}',
        "def util_1(): pass",
        "def util_2(): pass",
    ]
    metas = [
        {"file_path": "README.md", "chunk_type": "module"},
        {"file_path": ".gitignore", "chunk_type": "module"},
        {"file_path": "src/app/layout.tsx", "chunk_type": "imports"},
        {"file_path": "backend/app/main.py", "chunk_type": "imports"},
        {"file_path": "backend/app/main.py", "chunk_type": "function"},
        {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
        {"file_path": "backend/app/services/prediction.py", "chunk_type": "function"},
        {"file_path": "backend/app/services/market_data.py", "chunk_type": "function"},
        {"file_path": "src/components/landing/landing-sections.tsx", "chunk_type": "function"},
        {"file_path": "src/lib/mock-data.ts", "chunk_type": "module"},
        {"file_path": "backend/requirements.txt", "chunk_type": "module"},
        {"file_path": "package.json", "chunk_type": "module"},
        {"file_path": "backend/app/utils/a.py", "chunk_type": "function"},
        {"file_path": "backend/app/utils/b.py", "chunk_type": "function"},
    ]
    payload = {
        "ids": [ids],
        "documents": [docs],
        "metadatas": [metas],
        "distances": [[0.1 * i for i in range(len(ids))]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="Explain the complete architecture of this stock prediction project.",
        intent="architecture",
        response_intent="architecture",
    )
    out_ids = filtered["ids"][0]
    assert len(out_ids) <= 12
    assert "readme_stub" not in out_ids
    assert "gitignore" not in out_ids
    assert "layout_imports" not in out_ids
    assert "main_imports" not in out_ids
    # Core backbone files must be prioritized at the top
    assert "main_app" in out_ids[:5]
    assert "hero_fetch" in out_ids[:5]
    assert "pred_ml" in out_ids[:6]


def test_structured_architecture_fallback_on_timeout_preserves_sources_and_valid_citations():
    hero_doc = "async function fetchPrediction() {\n  const res = await fetch('http://localhost:8000/stock/X/prediction');\n}"
    stock_doc = "@router.get('/{ticker}/prediction')\nasync def get_prediction(ticker: str):\n    service = PredictionService()\n    return service.predict_next_day(ticker)"
    pred_doc = (
        "def predict_next_day(self, ticker: str):\n"
        "    model = RandomForestRegressor()\n"
        "    model.fit(X, y)\n"
        "    return model.predict(latest)"
    )

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "src/components/dashboard/instrument-hero.tsx",
        "backend/app/routers/stock.py",
        "backend/app/services/prediction.py",
    ]
    mock_search.search.return_value = {
        "ids": [["c1", "c2", "c3"]],
        "documents": [[hero_doc, stock_doc, pred_doc]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "src/components/dashboard/instrument-hero.tsx",
                "language": "typescript",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "InstrumentHero",
                "chunk_type": "function",
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "language": "python",
                "start_line": 1,
                "end_line": 4,
                "symbol_name": "get_prediction",
                "chunk_type": "function",
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "predict_next_day",
                "chunk_type": "function",
            },
        ]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    class _TimeoutLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            return LLMCompletion(
                text="",
                provider="ollama",
                model="llama3.2",
                finish_reason="timeout",
                status=CompletionStatus.PROVIDER_ERROR,
                error=TimeoutError("timed out"),
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _TimeoutLLM()

    res = rag.ask(
        "acme/repo",
        "Explain the complete architecture of this stock prediction project.",
        repository_id="acme/repo",
    )
    assert res["completion_status"] == "timeout"
    assert res["context_used"] == 3
    assert len(res["sources"]) == 3
    ans = res["answer"]
    assert "Verified Frontend Components" in ans
    assert "Verified Backend Components" in ans
    assert "Verified API Routes" in ans
    assert "Verified ML Components" in ans
    assert "Unverified / Scope Limitations" in ans

    # Citations in fallback must pass citation_verifier unchanged
    units = tuple(
        PackedContextUnit(
            repository_id="acme/repo",
            file_path=m["file_path"],
            language=m["language"],
            start_line=m["start_line"],
            end_line=m["end_line"],
            symbol_name=m["symbol_name"],
            chunk_type=m["chunk_type"],
            content=d,
            rank=i + 1,
            chunk_index=i,
        )
        for i, (m, d) in enumerate(zip(mock_search.search.return_value["metadatas"][0], [hero_doc, stock_doc, pred_doc]))
    )
    packed = PackedContextResult(
        units=units,
        formatted_context="",
        context_used=3,
        sources=res["sources"],
        budget_chars=4000,
        used_chars=100,
        raw_chunk_count=3,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )
    v = verify_citations(ans, packed)
    assert v.invalid_citation_count == 0
    assert v.valid_citation_count >= 3


def test_single_flight_ollama_serializes_concurrent_requests_and_tracks_queue_wait(monkeypatch):
    import threading
    import time
    from app.services.llm import llm_service as llm_mod

    active = 0
    max_active = 0
    guard = threading.Lock()

    def _fake_chat(**kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.15)
        with guard:
            active -= 1
        return {
            "model": "llama3.2",
            "message": {"content": "ok"},
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 2,
        }

    monkeypatch.setattr(llm_mod, "chat", _fake_chat)
    svc = LLMService(provider="ollama", model="llama3.2", timeout_seconds=10.0)
    results = []

    def _worker():
        results.append(svc.generate_completion("hello", max_tokens=16))

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    time.sleep(0.02)
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(results) == 2
    assert max_active == 1
    assert all(r.status == CompletionStatus.COMPLETED for r in results)
    assert any(r.queue_wait_seconds >= 0.05 for r in results)


def test_queue_timeout_when_slot_held_past_deadline(monkeypatch):
    import threading
    import time
    from app.services.llm import llm_service as llm_mod

    def _slow_chat(**kwargs):
        time.sleep(1.5)
        return {"model": "llama3.2", "message": {"content": "late"}, "done_reason": "stop"}

    monkeypatch.setattr(llm_mod, "chat", _slow_chat)
    svc1 = LLMService(provider="ollama", model="llama3.2", timeout_seconds=5.0)
    svc2 = LLMService(provider="ollama", model="llama3.2", timeout_seconds=1.0)
    res1 = []
    t1 = threading.Thread(target=lambda: res1.append(svc1.generate_completion("q1", max_tokens=16)))
    t1.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    r2 = svc2.generate_completion("q2", max_tokens=16, timeout_seconds=1.0)
    elapsed = time.monotonic() - t0
    t1.join(timeout=5.0)

    assert r2.status == CompletionStatus.PROVIDER_ERROR
    assert r2.finish_reason == "timeout"
    assert elapsed < 1.4


def test_overall_deadline_cancels_hung_client_chat_and_cleans_up(monkeypatch):
    import threading
    import time
    from app.services.llm import llm_service as llm_mod

    closed_flag = threading.Event()

    class _FakeHttpClient:
        def close(self):
            closed_flag.set()

    class _FakeOllamaClient:
        def __init__(self, timeout=None):
            self._client = _FakeHttpClient()

        def chat(self, **kwargs):
            closed_flag.wait(timeout=5.0)
            raise RuntimeError("socket closed")

    monkeypatch.setattr(llm_mod, "Client", _FakeOllamaClient)
    monkeypatch.setattr(llm_mod, "chat", llm_mod._DEFAULT_OLLAMA_CHAT)
    svc = LLMService(provider="ollama", model="llama3.2", timeout_seconds=1.0)
    t0 = time.monotonic()
    res = svc.generate_completion("hang", max_tokens=16, timeout_seconds=1.0)
    elapsed = time.monotonic() - t0

    assert closed_flag.is_set()
    assert res.status == CompletionStatus.PROVIDER_ERROR
    assert res.finish_reason == "timeout"
    assert elapsed < 2.2


def test_retry_continuation_blocked_when_remaining_budget_insufficient():
    import time
    from app.services.rag.rag_service import _safe_generate_completion

    calls = 0

    class _SlowOutputLimitLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        timeout_seconds = 10.0

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            nonlocal calls
            calls += 1
            time.sleep(0.6)
            return LLMCompletion(
                text="partial output",
                provider="ollama",
                model="llama3.2",
                finish_reason="length",
                status=CompletionStatus.OUTPUT_LIMIT,
            )

    gen = _safe_generate_completion(
        _SlowOutputLimitLLM(),
        "Explain architecture",
        max_tokens=128,
        total_timeout_seconds=1.0,
    )
    assert calls == 1
    assert gen.text == "partial output"


def test_low_memory_skips_llm_and_returns_grounded_fallback_with_citations(monkeypatch):
    import app.services.rag.rag_service as rag_mod

    monkeypatch.setattr(rag_mod, "get_available_ram_mb", lambda: 320.0)
    stock_doc = (
        "@router.get('/{ticker}/ohlcv')\n"
        "async def get_ohlcv(ticker: str, limit: int = Query(500, ge=20, le=2000)):\n"
        "    return []"
    )
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/stock.py"]
    mock_search.search.return_value = {
        "ids": [["s1"]],
        "documents": [[stock_doc]],
        "metadatas": [[{
            "repository_id": "acme/repo",
            "file_path": "backend/app/routers/stock.py",
            "language": "python",
            "start_line": 1,
            "end_line": 3,
            "symbol_name": "get_ohlcv",
            "chunk_type": "function",
        }]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    llm_calls = 0

    class _ProceedsUnderLowRamLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        timeout_seconds = 480.0
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, *args, **kwargs):
            nonlocal llm_calls
            llm_calls += 1
            return LLMCompletion(
                text="Endpoint get_ohlcv accepts limit [backend/app/routers/stock.py:L1-L3].",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _ProceedsUnderLowRamLLM()
    res = rag.ask("acme/repo", "What are the input parameters used in this project?", repository_id="acme/repo")

    assert llm_calls == 1
    assert res.get("completion_status") is None
    assert res["citation_status"] == "ALL_VALID"
    assert res["source_details"][0]["cited"] is True
    assert res["source_details"][0]["line_range"] == "L1-L3"


def test_q2_frontend_backend_filter_drops_ui_primitives_and_keeps_callers_and_routers():
    ids = ["sheet", "avatar", "landing", "init", "hero", "main_app", "router_stock", "svc_pred"]
    docs = [
        "export function Sheet() { return <div/>; }",
        "export function Avatar() { return <div/>; }",
        "export function Landing() { return <div/>; }",
        "",
        "const res = await fetch('http://localhost:8000/stock/X/prediction');",
        "app = FastAPI()\napp.include_router(stock.router)",
        "@router.get('/{ticker}/prediction')\ndef get_prediction(ticker: str): pass",
        "class PredictionService:\n    def predict_next_day(self, ticker: str): pass",
    ]
    metas = [
        {"file_path": "src/components/ui/sheet.tsx", "chunk_type": "function"},
        {"file_path": "src/components/ui/avatar.tsx", "chunk_type": "function"},
        {"file_path": "src/components/landing/landing-sections.tsx", "chunk_type": "function"},
        {"file_path": "backend/app/__init__.py", "chunk_type": "module"},
        {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        {"file_path": "backend/app/main.py", "chunk_type": "module"},
        {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
        {"file_path": "backend/app/services/prediction.py", "chunk_type": "class"},
    ]
    payload = {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [[0.1] * len(ids)]}
    filtered = filter_and_prioritize_evidence(
        payload,
        question="How does the frontend communicate with the backend?",
        intent="code",
        response_intent="data_flow_trace",
    )
    out_ids = filtered["ids"][0]
    assert "sheet" not in out_ids
    assert "avatar" not in out_ids
    assert "landing" not in out_ids
    assert "init" not in out_ids
    assert set(out_ids[:3]) == {"hero", "main_app", "router_stock"}


def test_q5_api_parameter_filtering_prioritizes_routers_and_schemas():
    ids = ["css", "tooltip", "readme", "router_stock", "schema_ai", "svc_ai"]
    docs = [
        ":root { --bg: #000; }",
        "export function Tooltip() { return <div/>; }",
        "# Stock Project",
        "@router.get('/{ticker}/ohlcv')\ndef get_ohlcv(ticker: str, limit: int = Query(500, ge=20, le=2000)): pass",
        "class AIAnalyzeRequest(BaseModel):\n    ticker: str = Field(..., min_length=1, max_length=32)",
        "class AIAnalysisService: pass",
    ]
    metas = [
        {"file_path": "src/app/globals.css", "chunk_type": "module"},
        {"file_path": "src/components/ui/tooltip.tsx", "chunk_type": "function"},
        {"file_path": "README.md", "chunk_type": "module"},
        {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
        {"file_path": "backend/app/schemas/ai.py", "chunk_type": "class"},
        {"file_path": "backend/app/services/ai_analysis.py", "chunk_type": "class"},
    ]
    payload = {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [[0.1] * len(ids)]}
    filtered = filter_and_prioritize_evidence(
        payload,
        question="What are the input parameters used in this project?",
        intent="code",
        response_intent="code_navigation",
    )
    out_ids = filtered["ids"][0]
    assert "css" not in out_ids
    assert "tooltip" not in out_ids
    assert "readme" not in out_ids
    assert out_ids[:2] == ["router_stock", "schema_ai"]


def test_normal_generation_succeeds_with_sufficient_ram(monkeypatch):
    import app.services.rag.rag_service as rag_mod

    monkeypatch.setattr(rag_mod, "get_available_ram_mb", lambda: 4096.0)
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/main.py"]
    mock_search.search.return_value = {
        "ids": [["m1"]],
        "documents": [["from fastapi import FastAPI\napp = FastAPI()"]],
        "metadatas": [[{
            "repository_id": "acme/repo",
            "file_path": "backend/app/main.py",
            "language": "python",
            "start_line": 1,
            "end_line": 2,
            "symbol_name": "app",
            "chunk_type": "module",
        }]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = mock_search.search.return_value
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    class _OkLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        timeout_seconds = 120.0
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            return LLMCompletion(
                text="FastAPI app [backend/app/main.py:L1-L2].",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _OkLLM()
    res = rag.ask("acme/repo", "What is in main.py?", repository_id="acme/repo")
    assert res.get("completion_status") is None
    assert "FastAPI app" in res["answer"]
    assert len(res["sources"]) == 1


def test_phase_g_480s_budget_and_timeout_config():
    from app.core.config import settings

    assert settings.OLLAMA_TIMEOUT_SECONDS == 480.0
    assert settings.RAG_GENERATION_TOTAL_BUDGET_SECONDS == 480.0
    svc = LLMService(provider="ollama")
    assert svc.timeout_seconds == 480.0


def test_prediction_impl_retrieved_and_constructor_stub_pruned():
    ids = ["pred_init", "pred_impl", "stock_router", "hero", "readme", "ui_btn", "utils"]
    docs = [
        "class PredictionService:\n    def __init__(self):\n        self.market = MarketDataService()",
        "def predict_next_day(self, ticker: str):\n    model = RandomForestRegressor(n_estimators=100)\n    model.fit(X, y)\n    return model.predict(latest)",
        "@router.get('/{ticker}/prediction')\nasync def get_prediction(ticker: str): pass",
        "await fetch('http://localhost:8000/stock/X/prediction')",
        "# Readme",
        "export const Button = () => null;",
        "export function cn() {}",
    ]
    metas = [
        {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
        {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
        {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
        {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        {"file_path": "README.md", "chunk_type": "module"},
        {"file_path": "src/components/ui/button.tsx", "chunk_type": "function"},
        {"file_path": "src/lib/utils.ts", "chunk_type": "function"},
    ]
    payload = {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [[0.1] * len(ids)]}
    filtered = filter_and_prioritize_evidence(
        payload,
        question="How does the machine learning prediction pipeline work?",
        intent="code",
        response_intent="machine_learning_explanation",
        secondary_intents=("machine_learning_explanation",),
    )
    out_ids = filtered["ids"][0]
    assert "pred_impl" in out_ids
    assert "pred_init" not in out_ids


def test_q2_retains_mock_data_and_main_py_while_dropping_ui_primitives():
    ids = ["sheet", "avatar", "hero", "main_app", "router_stock", "mock_data", "svc_pred"]
    docs = [
        "export function Sheet() { return <div/>; }",
        "export function Avatar() { return <div/>; }",
        "const res = await fetch('http://localhost:8000/stock/X/prediction');",
        "app = FastAPI()\napp.add_middleware(CORSMiddleware)\napp.include_router(stock.router)",
        "@router.get('/{ticker}/ohlcv')\ndef get_ohlcv(ticker: str): pass",
        "export function generateCandles(symbol: string) { return []; }",
        "def predict_next_day(self, ticker: str):\n    model = RandomForestRegressor()\n    model.fit(X, y)",
    ]
    metas = [
        {"file_path": "src/components/ui/sheet.tsx", "chunk_type": "function"},
        {"file_path": "src/components/ui/avatar.tsx", "chunk_type": "function"},
        {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        {"file_path": "backend/app/main.py", "chunk_type": "module"},
        {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
        {"file_path": "src/lib/mock-data.ts", "chunk_type": "function"},
        {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
    ]
    payload = {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [[0.1] * len(ids)]}
    filtered = filter_and_prioritize_evidence(
        payload,
        question="How does the frontend communicate with the backend?",
        intent="code",
        response_intent="code",
    )
    out_ids = filtered["ids"][0]
    assert "sheet" not in out_ids
    assert "avatar" not in out_ids
    assert "hero" in out_ids
    assert "main_app" in out_ids
    assert "mock_data" in out_ids
    assert "router_stock" in out_ids


def test_zero_citation_answer_marked_no_citations_and_unverified_sources():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/main.py"]
    mock_search.search.return_value = {
        "ids": [["m1"]],
        "documents": [["from fastapi import FastAPI\napp = FastAPI()"]],
        "metadatas": [[{
            "repository_id": "acme/repo",
            "file_path": "backend/app/main.py",
            "language": "python",
            "start_line": 1,
            "end_line": 2,
            "symbol_name": "app",
            "chunk_type": "module",
        }]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = mock_search.search.return_value
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    class _NoCiteLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        timeout_seconds = 480.0
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, *args, **kwargs):
            return LLMCompletion(
                text="The backend uses FastAPI without naming any file path.",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _NoCiteLLM()
    res = rag.ask("acme/repo", "What framework does the backend use?", repository_id="acme/repo")
    assert res["citation_status"] == "NO_CITATIONS"
    assert res["citation_summary"] == {"total": 0, "valid": 0, "invalid": 0}
    assert res["source_details"][0]["cited"] is False
    assert res["source_details"][0]["verification_status"] == "retrieved_only"


def test_zero_citation_repair_attaches_unambiguous_handle():
    from app.services.rag.citation_verifier import repair_zero_citations

    unit = PackedContextUnit(
        repository_id="acme/repo",
        file_path="backend/app/routers/stock.py",
        language="python",
        start_line=126,
        end_line=141,
        symbol_name="get_prediction",
        chunk_type="function",
        content="@router.get('/{ticker}/prediction')\nasync def get_prediction(ticker: str): pass",
        rank=1,
        chunk_index=0,
    )
    packed = PackedContextResult(
        units=(unit,),
        formatted_context="",
        context_used=1,
        sources=[{"file_path": "backend/app/routers/stock.py", "language": "python"}],
        budget_chars=4000,
        used_chars=100,
        raw_chunk_count=1,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )
    repaired = repair_zero_citations(
        "The endpoint `backend/app/routers/stock.py` defines get_prediction.",
        packed,
    )
    assert "[backend/app/routers/stock.py:L126-L141]" in repaired


def test_partial_citation_coverage_status():
    from app.services.rag.citation_verifier import compute_citation_status

    unit = PackedContextUnit(
        repository_id="acme/repo",
        file_path="backend/app/main.py",
        language="python",
        start_line=1,
        end_line=5,
        symbol_name="create_app",
        chunk_type="function",
        content="app = FastAPI()",
        rank=1,
        chunk_index=0,
    )
    packed = PackedContextResult(
        units=(unit,),
        formatted_context="",
        context_used=1,
        sources=[{"file_path": "backend/app/main.py", "language": "python"}],
        budget_chars=4000,
        used_chars=50,
        raw_chunk_count=1,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )
    v = verify_citations(
        "Valid [backend/app/main.py:L1-L5] and invalid [backend/app/missing.py:L1-L9].",
        packed,
    )
    status, summary = compute_citation_status(v)
    assert status == "PARTIALLY_VALID"
    assert summary == {"total": 2, "valid": 1, "invalid": 1}


def test_api_parameters_fallback_non_timeout_reason():
    from app.services.rag.api_parameter_extractor import (
        extract_fastapi_endpoints,
        format_api_parameters_fallback,
    )

    eps = extract_fastapi_endpoints({
        "backend/app/routers/stock.py": "@router.get('/{ticker}/risk')\nasync def get_risk(ticker: str):\n    return {}"
    })
    out = format_api_parameters_fallback(eps, reason="provider_error")
    assert "timed out" not in out.lower()
    assert "provider_error" in out
    assert "GET /{ticker}/risk" in out
