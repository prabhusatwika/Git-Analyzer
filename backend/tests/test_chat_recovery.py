import textwrap
from unittest.mock import MagicMock

from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag.api_parameter_extractor import (
    extract_fastapi_endpoints,
    format_api_parameters_fallback,
    is_api_parameter_query,
)
from app.services.rag.rag_service import RAGService


def test_api_parameter_extractor_distinguishes_path_query_body_and_excludes_depends():
    sources = {
        "backend/app/main.py": textwrap.dedent(
            """\
            app.include_router(stock.router, prefix="/stock")
            app.include_router(ai.router, prefix="/ai")
            """
        ),
        "backend/app/schemas/ai.py": textwrap.dedent(
            """\
            from pydantic import BaseModel, Field

            class AIAnalyzeRequest(BaseModel):
                ticker: str = Field(..., min_length=1, max_length=32)
                focus: str | None = Field(default=None, max_length=200)
                include_news_summary: bool = Field(default=True)
            """
        ),
        "backend/app/routers/stock.py": textwrap.dedent(
            """\
            from fastapi import APIRouter, Depends, Query

            @router.get("/{ticker}/ohlcv")
            async def get_ohlcv(
                ticker: str,
                period: str = Query("1y"),
                limit: int = Query(500, ge=20, le=2000),
                charts: ChartDataService = Depends(get_chart_data_service),
            ):
                return charts.fetch_ohlcv_sync(ticker, period=period, limit=limit)
            """
        ),
        "backend/app/routers/ai.py": textwrap.dedent(
            """\
            from fastapi import APIRouter, Depends
            from app.schemas.ai import AIAnalyzeRequest

            @router.post("/analyze")
            async def ai_analyze(
                body: AIAnalyzeRequest,
                svc: AIAnalysisService = Depends(get_ai_analysis_service),
            ):
                return svc.analyze(body)
            """
        ),
    }

    endpoints = extract_fastapi_endpoints(sources)
    assert len(endpoints) == 2

    ohlcv = next(ep for ep in endpoints if ep.handler_name == "get_ohlcv")
    assert ohlcv.http_method == "GET"
    assert ohlcv.path == "/stock/{ticker}/ohlcv"
    param_names = [p.name for p in ohlcv.parameters]
    assert param_names == ["ticker", "period", "limit"]
    assert "charts" not in param_names  # Depends(...) excluded from API inputs
    assert ohlcv.dependencies == ("charts: get_chart_data_service",)
    limit_p = next(p for p in ohlcv.parameters if p.name == "limit")
    assert limit_p.location == "query"
    assert limit_p.required is False
    assert limit_p.default == "500"
    assert "ge=20" in limit_p.constraints and "le=2000" in limit_p.constraints

    analyze = next(ep for ep in endpoints if ep.handler_name == "ai_analyze")
    assert analyze.http_method == "POST"
    assert analyze.path == "/ai/analyze"
    assert analyze.body_schema is not None
    assert [f.name for f in analyze.body_schema.fields] == [
        "ticker",
        "focus",
        "include_news_summary",
    ]
    assert analyze.body_schema.fields[0].required is True
    assert analyze.body_schema.fields[1].required is False
    assert analyze.body_schema.fields[2].default == "True"

    fb = format_api_parameters_fallback(
        endpoints,
        allowed_handles={"[backend/app/routers/stock.py:L3-L10]"},
    )
    assert "/stock/{ticker}/ohlcv" in fb
    assert "Internal `Depends(...)` injections (not API inputs)" in fb
    # Handle not in allowed_handles is not emitted as a fake [path:L#-L#] citation
    assert "[backend/app/routers/ai.py:" not in fb


def test_standard_chat_skips_architecture_retriever_while_complex_flow_keeps_it():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/stock.py"]
    mock_search.search.return_value = {
        "ids": [["c1"]],
        "documents": [["@router.get('/{ticker}')\nasync def get_stock(ticker: str):\n    return {}"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "language": "python",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "get_stock",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    mock_arch = MagicMock()
    mock_arch.retrieve.return_value = MagicMock(
        available=True,
        context_text="### System Topology\nNodes: 10",
        entities=[],
        sources=[],
    )

    from types import SimpleNamespace
    import uuid

    class _DummyLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            return LLMCompletion(
                text="get_stock accepts ticker [backend/app/routers/stock.py:L1-L3].",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(
        search_service=mock_search,
        profile_service=mock_profile,
        architecture_retriever=mock_arch,
    )
    rag.llm_service = _DummyLLM()

    uid = uuid.uuid4()
    conn_repo = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=uid,
        full_name="acme/repo",
        name="acme/repo",
        github_url=None,
        url=None,
    )
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.one_or_none.return_value = conn_repo
    mock_db.query.return_value.filter.return_value.distinct.return_value.all.return_value = [(12345,)]

    # Path A: API parameter question must NOT trigger ArchitectureRetriever
    res_param = rag.ask(
        "acme/repo",
        "Identify all request/input parameters accepted by the backend API endpoints.",
        repository_id="acme/repo",
        connected_repo=conn_repo,
        authenticated_user_id=uid,
        db=mock_db,
    )
    assert mock_arch.retrieve.call_count == 0
    assert res_param.get("architecture_context_used") is not True

    # Path B: Execution flow question MUST still trigger ArchitectureRetriever
    res_flow = rag.ask(
        "acme/repo",
        "Explain the complete execution flow from the frontend stock search input to the backend API response.",
        repository_id="acme/repo",
        authenticated_user_id=uid,
        connected_repo=conn_repo,
        db=mock_db,
    )
    assert mock_arch.retrieve.call_count == 1
    assert res_flow.get("architecture_context_used") is True


def test_generation_timeout_preserves_retrieved_evidence_and_uses_grounded_fallback():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/stock.py"]
    mock_search.search.return_value = {
        "ids": [["c1"]],
        "documents": [[
            "@router.get('/{ticker}/ohlcv')\n"
            "async def get_ohlcv(ticker: str, limit: int = Query(500, ge=20, le=2000)):\n"
            "    return {}\n"
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "language": "python",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "get_ohlcv",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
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
        "Identify all request/input parameters accepted by the backend API endpoints.",
        repository_id="acme/repo",
    )
    assert res["completion_status"] == "timeout"
    assert res["context_used"] == 1
    assert len(res["sources"]) == 1
    assert "get_ohlcv" in res["answer"]
    assert "ge=20" in res["answer"]
    assert "[backend/app/routers/stock.py:L1-L3]" in res["answer"]
