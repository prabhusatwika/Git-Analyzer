from unittest.mock import MagicMock

from app.services.llm.llm_service import LLMService
from app.services.rag.evidence_filter import (
    classify_evidence_kind,
    filter_and_prioritize_evidence,
)
from app.services.rag.prompt_service import PromptService
from app.services.rag.rag_service import RAGService


def test_classify_evidence_kind_separates_roles():
    assert (
        classify_evidence_kind("backend/app/services/prediction.py", "method", "")
        == "implementation"
    )
    assert classify_evidence_kind("backend/app/schemas/stock.py", "class", "") == "schema"
    assert (
        classify_evidence_kind("backend/requirements.txt", "configuration", "")
        == "configuration"
    )
    assert classify_evidence_kind("README.md", "documentation", "") == "documentation"
    assert (
        classify_evidence_kind("src/components/dashboard/instrument-hero.tsx", "function", "")
        == "frontend_ui"
    )


def test_q18_filters_distracting_ai_analysis_when_prediction_present():
    payload = {
        "ids": [["ai1", "ai2", "pred1"]],
        "documents": [[
            "model = settings.openai_model",
            "model: str = Field(..., description=\"openai model id or 'rules_v1'\")",
            "model = RandomForestRegressor(n_estimators=100)\nmodel.fit(X, y)",
        ]],
        "metadatas": [[
            {"file_path": "backend/app/services/ai_analysis.py", "chunk_type": "function"},
            {"file_path": "backend/app/schemas/ai.py", "chunk_type": "class"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
        ]],
        "distances": [[0.1, 0.15, 0.2]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question=(
            "Is the prediction model trained in real time on each request, "
            "or loaded from a pre-trained model file?"
        ),
        intent="code",
        response_intent="yes_no_verification",
        secondary_intents=("machine_learning_explanation",),
    )
    assert filtered["ids"][0] == ["pred1"]

    prompt = PromptService().build_code_prompt(
        context="[1] backend/app/services/prediction.py:L58-L66\nmodel.fit(X, y)",
        question="Is the prediction model trained in real time on each request?",
        intent="code",
        response_intent="yes_no_verification",
        secondary_intents=("machine_learning_explanation",),
    )
    assert "Never claim a model is loaded from a pre-trained file if `model.fit(...)`" in prompt


def test_q14_keeps_ai_analysis_when_openai_explicitly_asked():
    payload = {
        "ids": [["ai1", "pred1"]],
        "documents": [[
            "if self._settings.openai_api_key:\n    return await _openai_analyze(...)",
            "model.fit(X, y)",
        ]],
        "metadatas": [[
            {"file_path": "backend/app/services/ai_analysis.py", "chunk_type": "method"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
        ]],
        "distances": [[0.1, 0.2]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="How does POST /ai/analyze work when OPENAI_API_KEY is configured?",
        intent="code",
        response_intent="comparison",
    )
    assert set(filtered["ids"][0]) == {"ai1", "pred1"}


def test_q4_prioritizes_frontend_http_call_and_backend_router():
    payload = {
        "ids": [["init1", "ai1", "rt1", "fe1"]],
        "documents": [[
            '"""init"""',
            "async def _openai_analyze(): pass",
            "@router.get('/{ticker}/prediction')\nasync def get_prediction(): pass",
            "const res = await fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`);",
        ]],
        "metadatas": [[
            {"file_path": "backend/app/__init__.py", "chunk_type": "documentation"},
            {"file_path": "backend/app/services/ai_analysis.py", "chunk_type": "function"},
            {"file_path": "backend/app/routers/stock.py", "chunk_type": "function"},
            {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        ]],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    }
    ordered = filter_and_prioritize_evidence(
        payload,
        question=(
            "How does the frontend communicate with the FastAPI backend, "
            "and which endpoints are actually called by the UI?"
        ),
        intent="code",
        response_intent="code",
    )
    assert ordered["ids"][0][0] == "fe1"
    assert ordered["ids"][0][1] == "rt1"


def test_q25_prioritizes_requirements_and_prediction_imports():
    payload = {
        "ids": [["mock1", "pred_imp", "req1"]],
        "documents": [[
            "export const MOCK = [];",
            "from sklearn.ensemble import RandomForestRegressor",
            "fastapi>=0.115.0\nta>=0.11.0",
        ]],
        "metadatas": [[
            {"file_path": "src/lib/mock-data.ts", "chunk_type": "constants"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "imports"},
            {"file_path": "backend/requirements.txt", "chunk_type": "configuration"},
        ]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    ordered = filter_and_prioritize_evidence(
        payload,
        question=(
            "Why might a GET /stock/{ticker}/prediction request fail in a fresh "
            "environment installed only from backend/requirements.txt?"
        ),
        intent="debugging",
        response_intent="debugging",
    )
    assert ordered["ids"][0][:2] == ["req1", "pred_imp"]


def test_q13_and_q23_and_q24_prioritization_and_safeguards():
    q13_payload = {
        "ids": [["chart1", "pred1", "mkt1"]],
        "documents": [[
            "def _normalize_history_df(): pass",
            "df['returns'] = df['Close'].pct_change()",
            "def fetch_history_sync(): pass",
        ]],
        "metadatas": [[
            {"file_path": "backend/app/services/chart_data.py", "chunk_type": "function"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
            {"file_path": "backend/app/services/market_data.py", "chunk_type": "method"},
        ]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    q13_ordered = filter_and_prioritize_evidence(
        q13_payload,
        question=(
            "How is historical price data transformed before being passed into "
            "the machine learning prediction model?"
        ),
        intent="code",
        response_intent="data_flow_trace",
        secondary_intents=("machine_learning_explanation",),
    )
    assert q13_ordered["ids"][0][:2] == ["pred1", "mkt1"]

    q24_payload = {
        "ids": [["git1", "sch1", "ind1"]],
        "documents": [[
            "node_modules/",
            "class IndicatorSnapshot(BaseModel): pass",
            "class IndicatorsService: pass",
        ]],
        "metadatas": [[
            {"file_path": ".gitignore", "chunk_type": "configuration"},
            {"file_path": "backend/app/schemas/stock.py", "chunk_type": "class"},
            {"file_path": "backend/app/services/indicators.py", "chunk_type": "class"},
        ]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    q24_ordered = filter_and_prioritize_evidence(
        q24_payload,
        question="Which files would need to be modified to add a new technical indicator?",
        intent="code",
        response_intent="change_impact",
    )
    assert q24_ordered["ids"][0][:2] == ["sch1", "ind1"]

    dep_prompt = PromptService().build_code_prompt(
        context="[1] backend/app/services/risk.py:L11-L13",
        question="What dependencies exist between RiskService and MarketDataService?",
        intent="code",
        response_intent="architecture_dependency",
    )
    assert "Never claim a module imports itself" in dep_prompt
    assert "Never invert dependency directions" in dep_prompt


def test_missing_evidence_triggers_explicit_fallback_and_preserves_citations():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/services/prediction.py"]
    mock_search.search.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

    res = rag.ask("stock", "Where is the missing payment gateway?", repository_id="acme/stock")
    assert res["context_used"] == 0
    assert res["sources"] == []
    assert "couldn't find relevant indexed code" in res["answer"]
