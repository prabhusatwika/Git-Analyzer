from types import SimpleNamespace
from unittest.mock import MagicMock

from app.services.llm.llm_service import LLMService
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassification,
)
from app.services.rag.architecture_retriever import ArchitectureRetriever
from app.services.rag.context_packer import pack_context
from app.services.rag.rag_service import (
    RAGService,
    _deprioritize_boilerplate_chunks,
    _expand_split_functions_and_imports,
    _is_low_signal_boilerplate,
)


def test_deprioritize_boilerplate_chunks_moves_use_client_and_logger_back():
    payload = {
        "ids": [["b1", "b2", "s1", "b3", "s2"]],
        "documents": [[
            '"use client";',
            "class PredictionService:",
            "def predict_next_day(self, ticker: str):\n    model.fit(X, y)\n    return {}",
            "logger = logging.getLogger(__name__)",
            "export function InstrumentHero() {\n  fetch('http://localhost:8000/stock/X');\n}",
        ]],
        "metadatas": [[
            {"file_path": "src/components/ui/button.tsx", "chunk_type": "module"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "class"},
            {"file_path": "backend/app/services/prediction.py", "chunk_type": "method"},
            {"file_path": "backend/app/routers/stock.py", "chunk_type": "constants"},
            {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function"},
        ]],
        "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
    }
    filtered = _deprioritize_boilerplate_chunks(
        payload,
        question="What is the tech stack?",
        max_keep=3,
    )
    assert filtered["ids"][0] == ["b2", "s1", "s2"]


def test_python_class_declarations_not_classified_as_boilerplate():
    class_headers = [
        ("class PredictionService:", "backend/app/services/prediction.py"),
        ("class IndicatorsService:", "backend/app/services/indicators.py"),
        ("class RiskService:", "backend/app/services/risk.py"),
        ("class MarketDataService:", "backend/app/services/market_data.py"),
        ("class AIAnalysisService:", "backend/app/services/ai_analysis.py"),
        ("class PredictionService(BaseService):", "backend/app/services/prediction.py"),
    ]
    for doc, fp in class_headers:
        assert not _is_low_signal_boilerplate(
            doc,
            {"file_path": fp, "chunk_type": "class"},
            "What dependencies exist between services?",
        )


def test_genuine_boilerplate_detection_remains_intact():
    boilerplate_cases = [
        ('"use client";', {"file_path": "src/components/ui/button.tsx", "chunk_type": "module"}),
        ("'use server';", {"file_path": "src/app/actions.ts", "chunk_type": "module"}),
        (
            "logger = logging.getLogger(__name__)",
            {"file_path": "backend/app/routers/stock.py", "chunk_type": "constants"},
        ),
        (
            "from __future__ import annotations",
            {"file_path": "backend/app/models/enums.py", "chunk_type": "imports"},
        ),
        ("node_modules/", {"file_path": ".gitignore", "chunk_type": "module"}),
    ]
    for doc, meta in boilerplate_cases:
        assert _is_low_signal_boilerplate(doc, meta, "How does prediction work?")

    assert not _is_low_signal_boilerplate(
        "node_modules/",
        {"file_path": ".gitignore", "chunk_type": "module"},
        "What is in .gitignore?",
    )


def test_expand_split_functions_and_imports_recovers_model_fit_and_sklearn_import():
    mock_search = MagicMock()
    mock_search.retrieve_by_files_payload.return_value = {
        "ids": [["p_imp", "p_m1", "p_m2"]],
        "documents": [[
            "from sklearn.ensemble import RandomForestRegressor",
            "def predict_next_day(self, ticker: str):\n    df['rsi'] = 1",
            "    model = RandomForestRegressor()\n    model.fit(X, y)\n    return {}",
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 1,
                "end_line": 9,
                "symbol_name": "imports",
                "chunk_type": "imports",
            },
            {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 16,
                "end_line": 40,
                "symbol_name": "predict_next_day",
                "chunk_type": "method",
            },
            {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 38,
                "end_line": 66,
                "symbol_name": "predict_next_day",
                "chunk_type": "method",
            },
        ]],
        "distances": [[0.2, 0.1, 0.15]],
    }

    initial = {
        "ids": [["p_m1"]],
        "documents": [["def predict_next_day(self, ticker: str):\n    df['rsi'] = 1"]],
        "metadatas": [[
            {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 16,
                "end_line": 40,
                "symbol_name": "predict_next_day",
                "chunk_type": "method",
            }
        ]],
        "distances": [[0.1]],
    }
    expanded = _expand_split_functions_and_imports(
        mock_search,
        repository_name="stock",
        payload=initial,
        repository_id="acme/stock",
    )
    assert set(expanded["ids"][0]) == {"p_m1", "p_m2", "p_imp"}
    packed = pack_context(
        search_results=expanded,
        default_repository="stock",
        max_context_chars=8000,
    )
    assert "model.fit(X, y)" in packed.formatted_context
    assert "from sklearn.ensemble import RandomForestRegressor" in packed.formatted_context
    assert packed.sources[0]["file_path"] == "backend/app/services/prediction.py"


def test_q4_frontend_backend_question_triggers_cross_stack_fetch_search():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "src/components/dashboard/instrument-hero.tsx",
        "backend/app/routers/stock.py",
    ]

    def _search_side_effect(**kwargs):
        q = kwargs.get("query", "")
        if "fetch http://localhost" in q:
            return {
                "ids": [["fe1"]],
                "documents": [["fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`)"]],
                "metadatas": [[{
                    "repository_id": "acme/stock",
                    "file_path": "src/components/dashboard/instrument-hero.tsx",
                    "language": "typescript",
                    "start_line": 22,
                    "end_line": 38,
                    "symbol_name": "InstrumentHero",
                    "chunk_type": "function",
                }]],
                "distances": [[0.1]],
            }
        return {
            "ids": [["be1"]],
            "documents": [[
                "@router.get('/{ticker}/prediction')\nasync def get_prediction(): pass"
            ]],
            "metadatas": [[{
                "repository_id": "acme/stock",
                "file_path": "backend/app/routers/stock.py",
                "language": "python",
                "start_line": 126,
                "end_line": 141,
                "symbol_name": "get_prediction",
                "chunk_type": "function",
            }]],
            "distances": [[0.1]],
        }

    mock_search.search.side_effect = _search_side_effect
    mock_search.retrieve_by_files_payload.return_value = {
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
    rag.llm_service.generate_answer.return_value = (
        "InstrumentHero calls /stock/{symbol}/prediction "
        "[src/components/dashboard/instrument-hero.tsx:L22-L38]."
    )

    res = rag.ask(
        "stock",
        "How does the frontend communicate with the FastAPI backend, "
        "and which endpoints are actually called by the UI?",
        repository_id="acme/stock",
    )
    assert res["context_used"] == 2
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "http://localhost:8000/stock/${quote.symbol}/prediction" in sent_prompt


def test_q25_debugging_with_requirements_txt_merges_hybrid_results():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "backend/requirements.txt",
        "backend/app/services/prediction.py",
    ]
    mock_search.retrieve_by_files_payload.return_value = {
        "ids": [["req1"]],
        "documents": [["fastapi>=0.115.0\nta>=0.11.0"]],
        "metadatas": [[{
            "repository_id": "acme/stock",
            "file_path": "backend/requirements.txt",
            "language": "requirements",
            "start_line": 1,
            "end_line": 12,
        }]],
        "distances": [[0.1]],
    }
    mock_search.search.return_value = {
        "ids": [["pred1"]],
        "documents": [["from sklearn.ensemble import RandomForestRegressor"]],
        "metadatas": [[{
            "repository_id": "acme/stock",
            "file_path": "backend/app/services/prediction.py",
            "language": "python",
            "start_line": 1,
            "end_line": 9,
            "symbol_name": "imports",
            "chunk_type": "imports",
        }]],
        "distances": [[0.2]],
    }
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "scikit-learn is imported in [backend/app/services/prediction.py:L1-L9] "
        "but missing from [backend/requirements.txt:L1-L12]."
    )

    res = rag.ask(
        "stock",
        "Why might a GET /stock/{ticker}/prediction request fail in a fresh "
        "environment installed only from backend/requirements.txt?",
        repository_id="acme/stock",
    )
    assert res["context_used"] == 2
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "sklearn.ensemble" in sent_prompt
    assert "fastapi>=0.115.0" in sent_prompt


def test_architecture_retriever_dependency_direction_for_service_symbols():
    dep_graph = SimpleNamespace(
        file_nodes={
            "backend/app/services/market_data.py": SimpleNamespace(in_degree=3, out_degree=0),
            "backend/app/services/indicators.py": SimpleNamespace(in_degree=1, out_degree=1),
            "backend/app/services/risk.py": SimpleNamespace(in_degree=0, out_degree=2),
        },
        aggregated_edges=[
            SimpleNamespace(
                source_file="backend/app/services/indicators.py",
                target="backend/app/services/market_data.py",
            ),
            SimpleNamespace(
                source_file="backend/app/services/risk.py",
                target="backend/app/services/market_data.py",
            ),
            SimpleNamespace(
                source_file="backend/app/services/risk.py",
                target="backend/app/services/indicators.py",
            ),
        ],
        get_sccs_and_cycles=lambda max_cycles=5: ([], [], [], []),
    )
    mock_graph_svc = MagicMock()
    mock_graph_svc.get_active_graph.return_value = SimpleNamespace(
        id="g1",
        status="active",
        commit_hash="abc123",
        schema_version="1.0",
        total_nodes=3,
        total_edges=3,
        nodes=[],
    )
    mock_graph_svc.get_dependency_graph.return_value = dep_graph

    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.all.return_value = []

    retriever = ArchitectureRetriever(graph_service=mock_graph_svc)
    classification = ArchitectureQueryClassification(
        primary_intent=ArchitectureIntent.DEPENDENCIES,
        matched_intents=(ArchitectureIntent.DEPENDENCIES,),
        confidence=0.9,
        requires_architecture_context=True,
        extracted_entities=("MarketDataService", "IndicatorsService", "RiskService"),
    )
    res = retriever.retrieve(
        mock_db,
        SimpleNamespace(id="repo1"),
        "What dependencies exist between MarketDataService, IndicatorsService, and RiskService?",
        classification=classification,
    )
    assert res.available is True
    assert "Depends on (imports): backend/app/services/market_data.py" in res.context_text
    assert (
        "Imported by (dependents): backend/app/services/indicators.py, "
        "backend/app/services/risk.py"
    ) in res.context_text


def test_rag_service_emits_sanitized_progress_stages_without_code_leaks():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/main.py"]
    mock_search.search.return_value = {
        "ids": [["m1"]],
        "documents": [["SECRET_TOKEN = 'should_never_leak_in_progress'"]],
        "metadatas": [[{
            "repository_id": "acme/stock",
            "file_path": "backend/app/main.py",
            "language": "python",
            "start_line": 1,
            "end_line": 5,
        }]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = mock_search.search.return_value
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = "Main entry [backend/app/main.py:L1-L5]."

    events = []
    rag.ask(
        "stock",
        "What does backend/app/main.py do?",
        repository_id="acme/stock",
        progress_callback=events.append,
    )

    assert len(events) >= 7
    stage_pairs = [(e["stage"], e["status"]) for e in events]
    assert ("understanding_question", "active") in stage_pairs
    assert ("understanding_question", "completed") in stage_pairs
    assert ("searching_codebase", "completed") in stage_pairs
    assert ("connecting_relationships", "skipped") in stage_pairs
    assert ("analyzing_evidence", "completed") in stage_pairs
    assert ("preparing_answer", "completed") in stage_pairs
    assert ("verifying_references", "completed") in stage_pairs
    serialized = str(events)
    assert "SECRET_TOKEN" not in serialized
    assert "should_never_leak_in_progress" not in serialized


def test_q2_architecture_merge_and_pruning_preserve_hybrid_evidence():
    # Simulate 14 hybrid chunks where GT files sit at ranks 3, 11, 13, 14
    hybrid_items = [
        ("h1", "src/components/dashboard/instrument-hero.tsx", "export function Hero() {}"),
        ("h2", "src/components/dashboard/stock-search-bar.tsx", "export function SearchBar() {}"),
        ("h3", "src/lib/mock-data.ts", "export const MOCK_CANDLES = [];"),
        ("h4", "src/components/ui/button.tsx", "export const Button = () => null;"),
        ("h5", "src/components/charts/candlestick-chart.tsx", "export function Chart() {}"),
        ("h6", "backend/app/services/chart_data.py", "class ChartDataService: pass"),
        ("h7", "backend/app/services/ai_analysis.py", "class AIAnalysisService: pass"),
        ("h8", "src/components/layout/ai-assistant-panel.tsx", "export function Panel() {}"),
        ("h9", "backend/app/services/risk.py", "class RiskService: pass"),
        ("h10", "src/components/ui/card.tsx", "export const Card = () => null;"),
        ("h11", "src/app/(workspace)/stocks/[symbol]/page.tsx", "fetch('/stock/RELIANCE')"),
        ("h12", "backend/app/services/indicators.py", "class IndicatorsService: pass"),
        ("h13", "src/app/(workspace)/dashboard/page.tsx", "export default function Dashboard() {}"),
        ("h14", "backend/app/main.py", "app = FastAPI()"),
    ]
    hybrid_payload = {
        "ids": [[cid for cid, _, _ in hybrid_items]],
        "documents": [[doc for _, _, doc in hybrid_items]],
        "metadatas": [[
            {
                "repository_id": "acme/stock",
                "file_path": fp,
                "language": "python" if fp.endswith(".py") else "typescript",
                "start_line": 1,
                "end_line": 5,
            }
            for _, fp, _ in hybrid_items
        ]],
        "distances": [[0.05 * (i + 1) for i in range(len(hybrid_items))]],
    }

    # Simulate 12 architecture manifest chunks including a duplicate h14 id
    arch_items = [
        ("h14", "backend/app/main.py", "app = FastAPI()"),
        ("a1", "package.json", '{"name": "stock-ui"}'),
        ("a2", "backend/requirements.txt", "fastapi==0.115.0"),
        ("a3", "next.config.ts", "export default {};"),
        ("a4", "backend/app/config.py", "class Settings: pass"),
        ("a5", "src/app/layout.tsx", "export default function RootLayout() {}"),
        ("a6", "src/app/page.tsx", "export default function Home() {}"),
        ("a7", "backend/app/routers/stock.py", "@router.get('/stock')"),
        ("a8", "backend/app/routers/ai.py", "@router.post('/ai')"),
    ]
    arch_payload = {
        "ids": [[cid for cid, _, _ in arch_items]],
        "documents": [[doc for _, _, doc in arch_items]],
        "metadatas": [[
            {
                "repository_id": "acme/stock",
                "file_path": fp,
                "language": "python" if fp.endswith(".py") else "typescript",
                "start_line": 1,
                "end_line": 5,
            }
            for _, fp, _ in arch_items
        ]],
        "distances": [[0.1 for _ in arch_items]],
    }

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [fp for _, fp, _ in hybrid_items + arch_items]
    mock_search.search.return_value = hybrid_payload
    mock_search.retrieve_by_files_payload.return_value = arch_payload

    profile = SimpleNamespace(
        repository_id="acme/stock",
        repository_name="stock",
        entry_points=[SimpleNamespace(path="backend/app/main.py")],
        directory_tree=SimpleNamespace(
            path=".",
            files=["package.json", "backend/requirements.txt"],
            subdirs=[],
        ),
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
    )
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = profile

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "Mock data [src/lib/mock-data.ts:L1-L5] and live API "
        "[src/app/(workspace)/stocks/[symbol]/page.tsx:L1-L5] "
        "with backend [backend/app/main.py:L1-L5]."
    )

    res = rag.ask(
        "stock",
        (
            "Explain the overall architecture of the application, including which parts "
            "of the frontend use live backend APIs versus mock data."
        ),
        repository_id="acme/stock",
    )
    source_files = [s["file_path"] for s in res["sources"]]
    assert "src/lib/mock-data.ts" in source_files
    assert "src/app/(workspace)/stocks/[symbol]/page.tsx" in source_files
    assert "backend/app/main.py" in source_files
    assert "src/components/ui/button.tsx" not in source_files
    assert "src/components/ui/card.tsx" not in source_files


def test_q12_rank14_ticker_survives_deferred_truncation_and_boilerplate_stays_last():
    # Build 20 hybrid chunks: rank 1 has market_data.py, rank 2 has boilerplate
    # ("use client";), ranks 3..13 are filler, rank 14 has backend/app/utils/ticker.py,
    # ranks 15..20 are extra filler that must be bounded out by final_candidate_cap=16.
    items = [
        (
            "m1",
            "backend/app/services/market_data.py",
            "def fetch_history_sync(t):\n    return {'ohlcv': []}",
            "function",
        ),
        ("bp1", "src/components/ui/button.tsx", '"use client";', "module"),
    ]
    for i in range(3, 14):
        items.append((f"f{i}", f"src/other_{i}.ts", f"export const v{i} = {i};", "constants"))
    items.append(
        ("t14", "backend/app/utils/ticker.py", "def yfinance_symbol(s): return s + '.NS'", "func")
    )
    for i in range(15, 21):
        items.append((f"tail{i}", f"src/tail_{i}.ts", f"export const t{i} = {i};", "constants"))

    payload = {
        "ids": [[cid for cid, _, _, _ in items]],
        "documents": [[doc for _, _, doc, _ in items]],
        "metadatas": [[
            {
                "repository_id": "acme/stock",
                "file_path": fp,
                "language": "python" if fp.endswith(".py") else "typescript",
                "start_line": 1,
                "end_line": 2,
                "chunk_type": ctype,
            }
            for _, fp, _, ctype in items
        ]],
        "distances": [[0.04 * (i + 1) for i in range(len(items))]],
    }

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [fp for _, fp, _, _ in items]
    mock_search.search.return_value = payload
    mock_search.retrieve_by_files_payload.return_value = {
        "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
    }
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "Data comes from `fetch_history_sync` [backend/app/services/market_data.py:L1-L2]. "
        "Bare tickers are mapped by `yfinance_symbol` [backend/app/utils/ticker.py:L1-L2]."
    )

    res = rag.ask(
        "stock",
        "Where does historical stock OHLCV data originate, and how are bare tickers mapped?",
        repository_id="acme/stock",
    )
    source_files = [s["file_path"] for s in res["sources"]]
    assert "backend/app/services/market_data.py" in source_files
    assert "backend/app/utils/ticker.py" in source_files
    # Genuine boilerplate moved past final_candidate_cap=16 and excluded
    assert "src/components/ui/button.tsx" not in source_files
    assert res["context_used"] <= 16


def _run_fe_http_ordering_case(
    *,
    question: str,
    hybrid_items: list[tuple[str, str, str, str]],
    fe_items: list[tuple[str, str, str, str]],
    answer_text: str,
    profile: object = None,
    targeted_arch_items: list[tuple[str, str, str, str]] | None = None,
) -> tuple[dict[str, object], MagicMock, str]:
    """Run RAGService.ask with separate hybrid and FE-HTTP mock payloads."""
    def _lang(fp: str) -> str:
        if fp.endswith(".py"):
            return "python"
        return "markdown" if fp.endswith(".md") else "typescript"

    def _to_payload(items: list[tuple[str, str, str, str]]) -> dict[str, object]:
        return {
            "ids": [[cid for cid, _, _, _ in items]],
            "documents": [[doc for _, _, doc, _ in items]],
            "metadatas": [[
                {
                    "repository_id": "acme/stock",
                    "file_path": fp,
                    "language": _lang(fp),
                    "start_line": 1,
                    "end_line": 5,
                    "chunk_type": ctype,
                }
                for _, fp, _, ctype in items
            ]],
            "distances": [[0.05 * (i + 1) for i in range(len(items))]],
        }

    hybrid_payload = _to_payload(hybrid_items)
    fe_payload = _to_payload(fe_items)
    arch_payload = _to_payload(targeted_arch_items or [])

    mock_search = MagicMock()
    all_files = list(dict.fromkeys(
        [fp for _, fp, _, _ in hybrid_items]
        + [fp for _, fp, _, _ in fe_items]
        + [fp for _, fp, _, _ in (targeted_arch_items or [])]
    ))
    mock_search.list_indexed_files.return_value = all_files

    def _search_side_effect(**kwargs):
        if "fetch http://localhost" in kwargs.get("query", ""):
            return fe_payload
        return hybrid_payload

    mock_search.search.side_effect = _search_side_effect
    mock_search.retrieve_by_files_payload.return_value = arch_payload

    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = profile

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = answer_text

    res = rag.ask("stock", question, repository_id="acme/stock")
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    return res, mock_search, sent_prompt


def test_q1_fe_http_does_not_displace_readme_or_duplicate():
    hero_doc = "export function InstrumentHero() { return fetch('/stock/AAPL'); }"
    hybrid = [
        (
            "h1",
            "src/components/landing/landing-sections.tsx",
            "export function LandingSection() { return 1; }",
            "function",
        ),
        (
            "h2",
            "src/components/providers.tsx",
            "export function Providers() { return 1; }",
            "function",
        ),
        (
            "h3",
            "src/components/charts/candlestick-chart.tsx",
            "export function CandlestickChart() { return 1; }",
            "function",
        ),
        ("fe1", "src/components/dashboard/instrument-hero.tsx", hero_doc, "function"),
        ("r5", "README.md", "# Stock Prediction App\nFastAPI + Next.js stack.", "section"),
    ]
    fe = [("fe1", "src/components/dashboard/instrument-hero.tsx", hero_doc, "function")]
    res, _, sent_prompt = _run_fe_http_ordering_case(
        question=(
            "What is the purpose of this project, and what tech stack does it use "
            "across the frontend and backend?"
        ),
        hybrid_items=hybrid,
        fe_items=fe,
        answer_text="The app uses FastAPI and Next.js [README.md:L1-L5].",
    )
    assert res["context_used"] == 5
    pos_landing = sent_prompt.find("src/components/landing/landing-sections.tsx")
    pos_hero = sent_prompt.find("src/components/dashboard/instrument-hero.tsx")
    pos_readme = sent_prompt.find("README.md")
    assert 0 <= pos_landing < pos_hero < pos_readme
    assert sent_prompt.count("File: src/components/dashboard/instrument-hero.tsx") == 1


def test_q4_fe_http_appended_preserves_backend_router_positions_and_limit():
    hero_doc = "export function InstrumentHero() { return fetch('/stock/AAPL'); }"
    hybrid = [
        ("b1", "backend/app/main.py", "app = FastAPI()", "module"),
        ("b2", "backend/app/routers/ai.py", "def analyze_stock(): return {}", "function"),
        ("b3", "backend/app/routers/stock.py", "def get_prediction(): return {}", "function"),
    ]
    for i in range(4, 15):
        hybrid.append(
            (f"x{i}", f"backend/app/extra_{i}.py", f"def extra_{i}(): return {i}", "function")
        )
    fe = [
        ("fe1", "src/components/dashboard/instrument-hero.tsx", hero_doc, "function"),
        (
            "fe2",
            "src/components/dashboard/extra-widget.tsx",
            "export function ExtraWidget() { return fetch('/api/health'); }",
            "function",
        ),
        (
            "fe3",
            "src/components/dashboard/extra-widget-2.tsx",
            "export function ExtraWidget2() { return fetch('/api/ping'); }",
            "function",
        ),
    ]
    res, _, sent_prompt = _run_fe_http_ordering_case(
        question=(
            "How does the frontend communicate with the FastAPI backend, "
            "and which endpoints are actually called by the UI?"
        ),
        hybrid_items=hybrid,
        fe_items=fe,
        answer_text=(
            "The UI calls analyze_stock [backend/app/routers/ai.py:L1-L5]. "
            "It also calls get_prediction via InstrumentHero "
            "[backend/app/routers/stock.py:L1-L5] "
            "[src/components/dashboard/instrument-hero.tsx:L1-L5]."
        ),
    )
    pos_main = sent_prompt.find("backend/app/main.py")
    pos_ai = sent_prompt.find("backend/app/routers/ai.py")
    pos_stock = sent_prompt.find("backend/app/routers/stock.py")
    pos_hero = sent_prompt.find("src/components/dashboard/instrument-hero.tsx")
    assert 0 <= pos_main < pos_ai < pos_stock < pos_hero
    assert res["context_used"] <= 16


def test_q15_fe_http_appended_preserves_market_data_rank_one():
    hero_doc = "export function InstrumentHero() { return fetch('/stock/AAPL'); }"
    hybrid = [
        (
            "m1",
            "backend/app/services/market_data.py",
            "def fetch_history_sync(): raise ValueError('empty')",
            "function",
        ),
        ("c2", "backend/app/services/chart_data.py", "def build_chart(): return []", "function"),
    ]
    fe = [("fe1", "src/components/dashboard/instrument-hero.tsx", hero_doc, "function")]
    res, _, sent_prompt = _run_fe_http_ordering_case(
        question=(
            "What happens in the backend and frontend if the upstream yfinance "
            "data provider fails or returns empty history?"
        ),
        hybrid_items=hybrid,
        fe_items=fe,
        answer_text=(
            "Backend raises ValueError in fetch_history_sync "
            "[backend/app/services/market_data.py:L1-L5]. "
            "Frontend InstrumentHero fetches stock data "
            "[src/components/dashboard/instrument-hero.tsx:L1-L5]."
        ),
    )
    source_files = [s["file_path"] for s in res["sources"]]
    assert source_files[0] == "backend/app/services/market_data.py"
    assert "src/components/dashboard/instrument-hero.tsx" in source_files


def test_q2_architecture_preserves_all_four_gt_files_with_fe_http_secondary():
    hero_doc = "export function InstrumentHero() { return fetch('/stock/AAPL'); }"
    hybrid = [
        (
            "h1",
            "src/components/dashboard/stock-search-bar.tsx",
            "export function StockSearchBar() { return 1; }",
            "function",
        ),
        ("gt1", "src/lib/mock-data.ts", "export const MOCK_QUOTES = {};", "constants"),
        (
            "gt2",
            "src/app/(workspace)/stocks/[symbol]/page.tsx",
            "export default function StockPage() { return 1; }",
            "function",
        ),
        (
            "gt3",
            "src/app/(workspace)/dashboard/page.tsx",
            "export default function DashboardPage() { return 1; }",
            "function",
        ),
        ("gt4", "backend/app/main.py", "app = FastAPI()", "module"),
    ]
    fe = [("fe1", "src/components/dashboard/instrument-hero.tsx", hero_doc, "function")]
    arch = [("a1", "package.json", '{"name":"frontend"}', "json")]
    profile = SimpleNamespace(
        entry_points=[SimpleNamespace(path="backend/app/main.py")],
        directory_tree=None,
    )
    res, _, sent_prompt = _run_fe_http_ordering_case(
        question=(
            "Explain the overall architecture of the application, including which "
            "parts of the frontend use live backend APIs versus mock data."
        ),
        hybrid_items=hybrid,
        fe_items=fe,
        targeted_arch_items=arch,
        profile=profile,
        answer_text=(
            "StockPage and DashboardPage use live APIs and MOCK_QUOTES "
            "[src/app/(workspace)/stocks/[symbol]/page.tsx:L1-L5] "
            "[src/app/(workspace)/dashboard/page.tsx:L1-L5] "
            "[src/lib/mock-data.ts:L1-L5]. "
            "FastAPI app serves backend routes [backend/app/main.py:L1-L5]."
        ),
    )
    for expected in (
        "src/app/(workspace)/stocks/[symbol]/page.tsx",
        "src/app/(workspace)/dashboard/page.tsx",
        "src/lib/mock-data.ts",
        "backend/app/main.py",
        "src/components/dashboard/instrument-hero.tsx",
    ):
        assert expected in sent_prompt


def test_exact_file_query_bypasses_fe_http_search():
    res, mock_search, _ = _run_fe_http_ordering_case(
        question="How does backend/app/routers/stock.py communicate with the frontend?",
        hybrid_items=[],
        fe_items=[],
        targeted_arch_items=[
            ("s1", "backend/app/routers/stock.py", "def get_stock(): return {}", "function"),
        ],
        answer_text="Router exposes get_stock [backend/app/routers/stock.py:L1-L5].",
    )
    queries = [c.kwargs.get("query", "") for c in mock_search.search.call_args_list]
    assert not any("fetch http://localhost" in q for q in queries)
    assert [s["file_path"] for s in res["sources"]] == ["backend/app/routers/stock.py"]
