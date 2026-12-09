import textwrap
from unittest.mock import MagicMock

from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag.api_parameter_extractor import (
    classify_parameter_query_scope,
    extract_fastapi_endpoints,
    format_api_parameter_facts,
    is_api_parameter_query,
)
from app.services.rag.context_packer import PackedContextUnit
from app.services.rag.evidence_filter import filter_and_prioritize_evidence
from app.services.rag.prompt_service import PromptService
from app.services.rag.rag_service import RAGService


def _unit(
    file_path: str,
    start_line: int,
    end_line: int,
    *,
    content: str = "",
    symbol_name: str = "",
    chunk_type: str = "function",
    repository_id: str = "acme/repo",
) -> PackedContextUnit:
    return PackedContextUnit(
        file_path=file_path,
        language="python",
        repository_id=repository_id,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        chunk_type=chunk_type,
        content=content,
        rank=0,
        chunk_index=0,
        source_chunk_ids=("c1",),
    )


def test_parameter_query_scope_distinguishes_api_ml_and_broad_questions():
    assert classify_parameter_query_scope("What parameters does this endpoint accept?") == "api"
    assert classify_parameter_query_scope("What are the API parameters?") == "api"
    assert (
        classify_parameter_query_scope(
            "Identify all request/input parameters accepted by the backend API endpoints."
        )
        == "api"
    )
    assert is_api_parameter_query("What parameters does this endpoint accept?") is True
    assert is_api_parameter_query("What are the API parameters?") is True

    assert classify_parameter_query_scope("What are the model inputs and hyperparameters?") == "ml"
    assert is_api_parameter_query("What are the model inputs and hyperparameters?") is False

    assert classify_parameter_query_scope("Give me all input parameters used in this project.") == "broad"
    assert classify_parameter_query_scope("Give the input parameters used in this project.") == "broad"
    assert is_api_parameter_query("Give me all input parameters used in this project.") is False


def test_extract_fastapi_endpoints_covers_path_query_body_header_constraints_and_excludes_depends():
    sources = {
        "backend/app/main.py": "app.include_router(orders.router, prefix='/api/v1/orders')\n",
        "backend/app/schemas/orders.py": textwrap.dedent(
            """\
            from pydantic import BaseModel, Field

            class OrderCreate(BaseModel):
                symbol: str = Field(..., min_length=1, max_length=12)
                quantity: int = Field(10, ge=1, le=1000)
                note: str | None = Field(default=None, max_length=120)
            """
        ),
        "backend/app/routers/orders.py": textwrap.dedent(
            """\
            from fastapi import APIRouter, Depends, Header, Path, Query
            from app.schemas.orders import OrderCreate

            @router.post("/{account_id}")
            async def create_order(
                payload: OrderCreate,
                account_id: str = Path(..., min_length=3),
                dry_run: bool = Query(False),
                x_request_id: str = Header(..., min_length=8),
                db: Session = Depends(get_db),
                svc: OrderService = Depends(get_order_service),
            ):
                return {"account_id": account_id, "dry_run": dry_run}
            """
        ),
    }

    endpoints = extract_fastapi_endpoints(sources)
    assert len(endpoints) == 1
    ep = endpoints[0]
    assert ep.http_method == "POST"
    assert ep.path == "/api/v1/orders/{account_id}"

    by_name = {p.name: p for p in ep.parameters}
    assert set(by_name.keys()) == {"payload", "account_id", "dry_run", "x_request_id"}
    assert "db" not in by_name
    assert "svc" not in by_name
    assert ep.dependencies == ("db: get_db", "svc: get_order_service")

    assert by_name["payload"].location == "body"
    assert by_name["account_id"].location == "path"
    assert by_name["account_id"].required is True
    assert "min_length=3" in by_name["account_id"].constraints
    assert by_name["dry_run"].location == "query"
    assert by_name["dry_run"].required is False
    assert by_name["dry_run"].default == "False"
    assert by_name["x_request_id"].location == "header"
    assert by_name["x_request_id"].required is True
    assert "min_length=8" in by_name["x_request_id"].constraints

    assert ep.body_schema is not None
    fields = {f.name: f for f in ep.body_schema.fields}
    assert fields["symbol"].required is True
    assert "min_length=1" in fields["symbol"].constraints
    assert "max_length=12" in fields["symbol"].constraints
    assert fields["quantity"].default == "10"
    assert "ge=1" in fields["quantity"].constraints
    assert fields["note"].required is False


def test_format_api_parameter_facts_restricts_citations_to_packed_units():
    sources = {
        "backend/app/schemas/ai.py": textwrap.dedent(
            """\
            from pydantic import BaseModel, Field

            class AIRequest(BaseModel):
                ticker: str = Field(..., min_length=1)
            """
        ),
        "backend/app/routers/stock.py": textwrap.dedent(
            """\
            @router.get("/quote/{ticker}")
            def get_quote(ticker: str, svc = Depends(get_quote_svc)):
                return {}
            """
        ),
        "backend/app/routers/ai.py": textwrap.dedent(
            """\
            from app.schemas.ai import AIRequest

            @router.post("/analyze")
            def analyze(body: AIRequest, svc = Depends(get_ai_svc)):
                return {}
            """
        ),
    }
    endpoints = extract_fastapi_endpoints(sources)
    assert len(endpoints) == 2

    # Only stock.py is packed; ai.py and schemas/ai.py are NOT packed.
    packed_units = (
        _unit("backend/app/routers/stock.py", 1, 3, symbol_name="get_quote"),
    )
    facts = format_api_parameter_facts(endpoints, packed_units=packed_units, max_chars=800)
    assert "[backend/app/routers/stock.py:L1-L3]" in facts
    assert "Internal `Depends(...)` injections (not API inputs): svc: get_quote_svc" in facts
    assert "routers/ai.py" not in facts
    assert "schemas/ai.py" not in facts

    # If ai.py is packed without schemas/ai.py, schema fields & schema handle are omitted
    packed_ai_only = (
        _unit("backend/app/routers/ai.py", 1, 5, symbol_name="analyze"),
    )
    facts_ai = format_api_parameter_facts(endpoints, packed_units=packed_ai_only, max_chars=800)
    assert "[backend/app/routers/ai.py:L1-L5]" in facts_ai
    assert "Schema `AIRequest`" not in facts_ai
    assert "schemas/ai.py" not in facts_ai


def test_evidence_filter_retains_more_than_12_router_and_schema_chunks_for_api_queries():
    ids = [f"c{i}" for i in range(18)]
    docs = [f"@router.get('/r{i}')\ndef ep_{i}(q{i}: str):\n    return {{}}" for i in range(10)]
    docs += [f"class Req{i}(BaseModel):\n    field_{i}: str = Field(..., min_length=1)" for i in range(8)]
    metas = [
        {
            "file_path": f"backend/app/routers/r{i}.py",
            "chunk_type": "function",
            "start_line": 1,
            "end_line": 3,
            "symbol_name": f"ep_{i}",
        }
        for i in range(10)
    ] + [
        {
            "file_path": f"backend/app/schemas/s{i}.py",
            "chunk_type": "class",
            "start_line": 1,
            "end_line": 2,
            "symbol_name": f"Req{i}",
        }
        for i in range(8)
    ]
    payload = {
        "ids": [ids],
        "documents": [docs],
        "metadatas": [metas],
        "distances": [[0.1] * 18],
    }

    filtered = filter_and_prioritize_evidence(
        payload,
        question="What are the API parameters?",
        intent="parameters",
        response_intent="parameters",
    )
    kept_ids = filtered["ids"][0]
    assert len(kept_ids) == 18


def test_prompt_service_separates_api_ml_and_broad_parameter_prompts():
    ps = PromptService()
    ctx = "def predict(): pass"

    api_prompt = ps.build_project_analysis_prompt(
        context=ctx,
        question="What are the API parameters?",
        intent="parameters",
    )
    assert "ONLY actual HTTP/API request parameters" in api_prompt
    assert "Never classify FastAPI `Depends()` providers" in api_prompt

    ml_prompt = ps.build_project_analysis_prompt(
        context=ctx,
        question="What are the model inputs and hyperparameters?",
        intent="parameters",
    )
    assert "ONLY machine-learning model input features, hyperparameters" in ml_prompt
    assert "Do not mix API/HTTP request parameters" in ml_prompt

    broad_prompt = ps.build_project_analysis_prompt(
        context=ctx,
        question="Give me all input parameters used in this project.",
        intent="parameters",
    )
    assert "API / HTTP Request Parameters" in broad_prompt
    assert "`Depends()` Dependency Injections" in broad_prompt
    assert "Configuration / Environment Variables" in broad_prompt
    assert "Internal Function Arguments" in broad_prompt
    assert "Outputs / Return Values" in broad_prompt


def test_normal_llm_workflow_receives_extracted_api_facts_and_preserves_citations():
    router_doc = textwrap.dedent(
        """\
        @router.get("/quote/{ticker}")
        async def get_quote(
            ticker: str,
            limit: int = Query(50, ge=1, le=500),
            svc: QuoteService = Depends(get_quote_service),
        ):
            return {}"""
    )
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/stock.py"]
    mock_search.search.return_value = {
        "ids": [["c1"]],
        "documents": [[router_doc]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "language": "python",
                "start_line": 1,
                "end_line": 7,
                "symbol_name": "get_quote",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = mock_search.search.return_value
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    captured_prompts: list[str] = []

    class _RecordingLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            captured_prompts.append(prompt)
            return LLMCompletion(
                text=(
                    "## VERIFIED\n"
                    "- `GET /quote/{ticker}` (`get_quote`) accepts `ticker` (path) and "
                    "`limit` (query, default=50, ge=1, le=500) [backend/app/routers/stock.py:L1-L7]."
                ),
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _RecordingLLM()

    res = rag.ask(
        "acme/repo",
        "What parameters does the quote endpoint accept?",
        repository_id="acme/repo",
    )

    assert len(captured_prompts) == 1
    prompt_sent = captured_prompts[0]
    assert "VERIFIED CODE FACTS:" in prompt_sent
    assert "`GET /quote/{ticker}`" in prompt_sent
    assert "`limit` (query" in prompt_sent
    assert "Internal `Depends(...)` injections (not API inputs): svc: get_quote_service" in prompt_sent
    assert "[backend/app/routers/stock.py:L1-L7]" in prompt_sent

    assert res["citation_status"] == "ALL_VALID"
    assert "## VERIFIED" in res["answer"]
    assert "[backend/app/routers/stock.py:L1-L7]" in res["answer"]


def test_format_settings_parameter_facts_restricts_to_packed_units():
    from app.services.rag.api_parameter_extractor import format_settings_parameter_facts

    cfg_src = textwrap.dedent(
        """\
        from pydantic_settings import BaseSettings

        class Settings(BaseSettings):
            OPENAI_API_KEY: str | None = None
            OPENAI_MODEL: str = "gpt-4o-mini"
            DEFAULT_YF_SUFFIX: str = ""
        """
    )
    packed_units = (
        _unit("backend/app/config.py", 1, 6, content=cfg_src, symbol_name="Settings", chunk_type="class"),
    )
    facts = format_settings_parameter_facts(
        {"backend/app/config.py": cfg_src},
        packed_units=packed_units,
        max_chars=400,
    )
    assert "Configuration / Environment Variables (`Settings`):" in facts
    assert "`OPENAI_API_KEY` (`str | None`)" in facts
    assert "`OPENAI_MODEL` (`str`)" in facts
    assert "`DEFAULT_YF_SUFFIX` (`str`)" in facts
    assert "[backend/app/config.py:L1-L6]" in facts

    # If config.py is not in packed_units, no unverified handle is emitted
    assert (
        format_settings_parameter_facts(
            {"backend/app/config.py": cfg_src},
            packed_units=(_unit("backend/app/other.py", 1, 5),),
        )
        == ""
    )


def test_broad_input_parameters_query_retrieves_routers_schemas_config_and_prediction():
    router_doc = textwrap.dedent(
        """\
        @router.get("/quote/{ticker}")
        async def get_quote(
            ticker: str,
            limit: int = Query(50, ge=1, le=500),
            svc: QuoteService = Depends(get_quote_service),
        ):
            return {}"""
    )
    cfg_doc = textwrap.dedent(
        """\
        from pydantic_settings import BaseSettings

        class Settings(BaseSettings):
            OPENAI_API_KEY: str | None = None
            DEFAULT_YF_SUFFIX: str = ""
        """
    )
    pred_doc = textwrap.dedent(
        """\
        def predict_next_day(df):
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            return model"""
    )

    all_chunks = {
        "backend/app/routers/stock.py": ("c_router", router_doc, 1, 7, "get_quote", "function"),
        "backend/app/config.py": ("c_cfg", cfg_doc, 1, 5, "Settings", "class"),
        "backend/app/services/prediction.py": ("c_pred", pred_doc, 1, 3, "predict_next_day", "function"),
    }

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = list(all_chunks.keys())
    mock_search.search.return_value = {
        "ids": [["c_cfg"]],
        "documents": [[cfg_doc]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/config.py",
                "language": "python",
                "start_line": 1,
                "end_line": 5,
                "symbol_name": "Settings",
                "chunk_type": "class",
            }
        ]],
        "distances": [[0.2]],
    }

    def _retrieve_by_files(repo_name, files, max_results=10, **kwargs):
        ids, docs, metas, dists = [], [], [], []
        for fp in files:
            if fp in all_chunks:
                cid, doc, s, e, sym, ctype = all_chunks[fp]
                ids.append(cid)
                docs.append(doc)
                metas.append(
                    {
                        "repository_id": "acme/repo",
                        "file_path": fp,
                        "language": "python",
                        "start_line": s,
                        "end_line": e,
                        "symbol_name": sym,
                        "chunk_type": ctype,
                    }
                )
                dists.append(0.1)
        return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [dists]}

    mock_search.retrieve_by_files_payload.side_effect = _retrieve_by_files
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    captured_prompts: list[str] = []

    class _RecordingLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            captured_prompts.append(prompt)
            return LLMCompletion(
                text=(
                    "## VERIFIED\n"
                    "- `GET /quote/{ticker}` accepts `ticker` and `limit` [backend/app/routers/stock.py:L1-L7].\n"
                    "- `Settings` defines `OPENAI_API_KEY` and `DEFAULT_YF_SUFFIX` [backend/app/config.py:L1-L5]."
                ),
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _RecordingLLM()

    res = rag.ask(
        "acme/repo",
        "what are the input parameters in this project",
        repository_id="acme/repo",
    )

    assert len(captured_prompts) == 1
    prompt_sent = captured_prompts[0]
    assert "VERIFIED CODE FACTS:" in prompt_sent
    assert "`GET /quote/{ticker}`" in prompt_sent
    assert "[backend/app/routers/stock.py:L1-L7]" in prompt_sent
    assert "Configuration / Environment Variables (`Settings`):" in prompt_sent
    assert "[backend/app/config.py:L1-L5]" in prompt_sent
    assert "predict_next_day" in prompt_sent
    assert res["citation_status"] == "ALL_VALID"
    assert res["context_used"] == 3


def test_evidence_filter_prioritizes_prediction_ml_file_for_broad_param_query():
    payload = {
        "ids": [["c_dep", "c_svc", "c_pred", "c_router"]],
        "documents": [[
            "def get_svc(): return Svc()",
            "def helper(): pass",
            "def predict_next_day(df):\n    model = RandomForestRegressor()\n    model.fit(X, y)",
            "@router.get('/x')\ndef ep(): pass",
        ]],
        "metadatas": [
            [{"file_path": "backend/app/dependencies.py", "chunk_type": "function", "start_line": 1, "end_line": 1, "symbol_name": "get_svc"},
             {"file_path": "backend/app/services/other.py", "chunk_type": "function", "start_line": 1, "end_line": 1, "symbol_name": "helper"},
             {"file_path": "backend/app/services/prediction.py", "chunk_type": "function", "start_line": 1, "end_line": 3, "symbol_name": "predict_next_day"},
             {"file_path": "backend/app/routers/stock.py", "chunk_type": "function", "start_line": 1, "end_line": 2, "symbol_name": "ep"}],
        ],
        "distances": [[0.1, 0.1, 0.3, 0.2]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="what are the input parameters in this project",
        intent="parameters",
        response_intent="parameters",
    )
    assert filtered["ids"][0][:2] == ["c_router", "c_pred"]


def test_clean_answer_artifacts_collapses_duplicate_cite_as_handle():
    from app.services.rag.rag_service import _clean_answer_artifacts

    raw = (
        "X: features [backend/app/services/prediction.py:L41-L84] "
        "Cite As: [backend/app/services/prediction.py:L41-L84]"
    )
    cleaned = _clean_answer_artifacts(raw)
    assert cleaned == "X: features [backend/app/services/prediction.py:L41-L84]"


def test_format_ml_parameter_facts_extracts_features_and_target_within_packed_units():
    from app.services.rag.api_parameter_extractor import format_ml_parameter_facts

    pred_src = "\n".join([""] * 40) + textwrap.dedent(
        """\
        def predict_next_day(df):
            features = ["rsi", "macd", "sma20", "sma50", "returns", "volatility", "Volume"]
            df["target"] = df["close"].shift(-1)
            return df
        """
    )
    packed_units = (
        _unit("backend/app/services/prediction.py", 41, 84, content=pred_src, symbol_name="predict_next_day"),
    )
    facts = format_ml_parameter_facts(
        {"backend/app/services/prediction.py": pred_src},
        packed_units=packed_units,
        max_chars=500,
    )
    assert "ML Input Features (`features`):" in facts
    assert "`rsi`, `macd`, `sma20`, `sma50`, `returns`, `volatility`, `Volume`" in facts
    assert "ML Target Variable (`df['target']`):" in facts
    assert "[backend/app/services/prediction.py:L41-L84]" in facts

    assert (
        format_ml_parameter_facts(
            {"backend/app/services/prediction.py": pred_src},
            packed_units=(_unit("backend/app/services/other.py", 1, 5),),
        )
        == ""
    )
