"""Regression tests for Phase 6C.5C execution-flow classification and CrossStackExpander."""

from __future__ import annotations

import json
from typing import Any

from app.services.architecture.api_discovery_service import RepositoryApiIndex
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.execution_flow_extractor import ClientRequestEvidence
from app.services.architecture.execution_flow_service import (
    RepositoryExecutionFlowIndex,
    match_client_requests_to_routes,
)
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassifier,
)
from app.services.rag.cross_stack_expander import (
    CrossStackExpander,
    normalize_http_path_for_retrieval,
    route_paths_match_for_retrieval,
)


class _StubSearchService:
    """In-memory repository-scoped search stub for deterministic cross-stack tests."""

    def __init__(self, repo_chunks: dict[str, list[dict[str, Any]]]) -> None:
        # repo_chunks: {repository_id: [ {id, document, metadata, distance}, ... ]}
        self.repo_chunks = repo_chunks

    def list_indexed_files(
        self, repository_name: str, *, repository_id: str | None = None
    ) -> list[str]:
        scope = repository_id or repository_name
        chunks = self.repo_chunks.get(scope, [])
        return sorted({str(c["metadata"]["file_path"]) for c in chunks})

    def retrieve_by_files_payload(
        self,
        repository_name: str,
        file_paths: list[str],
        *,
        repository_id: str | None = None,
        max_results: int | None = None,
    ) -> dict[str, Any]:
        scope = repository_id or repository_name
        wanted = {fp.replace("\\", "/") for fp in file_paths}
        matched = [
            c
            for c in self.repo_chunks.get(scope, [])
            if str(c["metadata"]["file_path"]).replace("\\", "/") in wanted
        ]
        if max_results is not None:
            matched = matched[:max_results]
        return {
            "ids": [[c["id"] for c in matched]],
            "documents": [[c["document"] for c in matched]],
            "metadatas": [[c["metadata"] for c in matched]],
            "distances": [[c.get("distance", 0.2) for c in matched]],
        }


def _chunk(
    cid: str,
    file_path: str,
    document: str,
    *,
    symbol_name: str = "",
    chunk_type: str = "function",
    start_line: int = 1,
    end_line: int = 20,
    repository_id: str = "repo-1",
) -> dict[str, Any]:
    return {
        "id": cid,
        "document": document,
        "metadata": {
            "file_path": file_path,
            "symbol_name": symbol_name,
            "chunk_type": chunk_type,
            "start_line": start_line,
            "end_line": end_line,
            "repository_id": repository_id,
        },
        "distance": 0.2,
    }


def test_execution_flow_classification_positive_and_negative() -> None:
    classifier = ArchitectureQueryClassifier()

    positive_queries = [
        "Trace the end-to-end flow when a user opens a stock page for a symbol.",
        "What happens when a user searches for a stock symbol in the frontend search bar?",
        "How does the frontend communicate with the FastAPI backend?",
        "Which endpoints are actually called by the UI?",
        "What happens in the backend and frontend if yfinance fails?",
        "Follow the request from the UI to the backend.",
        "Which components call this service?",
    ]
    for q in positive_queries:
        res = classifier.classify(q)
        assert res.requires_architecture_context is True, f"Expected arch context for: {q}"
        assert ArchitectureIntent.EXECUTION_FLOW in res.matched_intents or res.primary_intent in {
            ArchitectureIntent.EXECUTION_FLOW,
            ArchitectureIntent.MIXED,
        }, f"Expected EXECUTION_FLOW for: {q}, got {res}"

    negative_queries = [
        "How does binary search work?",
        "What does predict_next_day return?",
        "Explain the RandomForestRegressor parameters.",
    ]
    for q in negative_queries:
        res = classifier.classify(q)
        assert res.primary_intent == ArchitectureIntent.GENERAL_CODE, (
            f"Over-classified ordinary question {q!r} as {res.primary_intent}"
        )
        assert res.requires_architecture_context is False


def test_a_absolute_origin_http_matching_and_security_preservation() -> None:
    # 1. Verify existing strict security check in match_client_requests_to_routes is preserved
    req = ClientRequestEvidence(
        request_id="req-1",
        repository_id="repo-1",
        source_file="src/components/hero.tsx",
        line_number=25,
        enclosing_function="Hero",
        client="fetch",
        http_method="GET",
        method_resolution_status="resolved_default",
        raw_url_expression="`http://localhost:8000/stock/${symbol}/prediction`",
        resolved_url="http://localhost:8000/stock/{symbol}/prediction",
        resolution_status="resolved",
        path_template="/stock/{param}/prediction",
        path_template_resolution_status="resolved",
        dynamic_path_segments=(1,),
        origin="http://localhost:8000",
    )
    ep = DiscoveredEndpoint(
        endpoint_id="ep-1",
        http_method="GET",
        route_path="/{ticker}/prediction",
        effective_route_path="/stock/{ticker}/prediction",
        effective_route_status="resolved",
        handler_name="get_prediction",
        handler_declaration_id=None,
        file_path="backend/app/routers/stock.py",
        start_line=126,
        end_line=141,
        framework="fastapi",
    )
    exec_idx = RepositoryExecutionFlowIndex(
        repository_id="repo-1",
        graph_id="g-1",
        entry_points=[],
        call_edges=[],
        sources=[],
        sinks=[],
        flows=[],
        diagnostics=[],
        client_requests=[req],
    )
    api_idx = RepositoryApiIndex(
        repository_id="repo-1",
        graph_id="g-1",
        endpoints=[ep],
    )
    assert match_client_requests_to_routes(exec_idx, api_idx) == []

    # 2. Verify retrieval-specific matcher resolves localhost URLs to exact backend route
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "fe-1",
                    "src/components/hero.tsx",
                    'const res = await fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`);',
                    symbol_name="Hero",
                ),
                _chunk(
                    "main-1",
                    "backend/app/main.py",
                    'app.include_router(stock.router, prefix="/stock", tags=["stock"])',
                    symbol_name="create_app",
                ),
                _chunk(
                    "rt-ohlcv",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/ohlcv")\nasync def get_ohlcv(ticker: str):\n    pass',
                    symbol_name="get_ohlcv",
                    start_line=26,
                    end_line=50,
                ),
                _chunk(
                    "rt-pred",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/prediction")\nasync def get_prediction(ticker: str):\n    return {}',
                    symbol_name="get_prediction",
                    start_line=126,
                    end_line=141,
                ),
            ]
        }
    )
    primary = {
        "ids": [["fe-1"]],
        "documents": [[stub.repo_chunks["repo-1"][0]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][0]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace the end-to-end flow",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    added_ids = res.payload["ids"][0]
    assert "rt-pred" in added_ids
    assert "rt-ohlcv" not in added_ids


def test_b_dynamic_url_matching() -> None:
    assert (
        normalize_http_path_for_retrieval("http://localhost:8000/stock/${quote.symbol}/prediction")
        == "/stock/{param}/prediction"
    )
    assert (
        normalize_http_path_for_retrieval("/api/v1/users/:userId/orders?limit=10")
        == "/api/v1/users/{param}/orders"
    )
    assert route_paths_match_for_retrieval(
        "/stock/${quote.symbol}/prediction", "/stock/{ticker}/prediction"
    )
    assert not route_paths_match_for_retrieval(
        "/stock/${quote.symbol}/prediction", "/stock/{ticker}/ohlcv"
    )
    assert not route_paths_match_for_retrieval("/users/{id}", "/users/{id}/profile")


def test_c_route_to_service_traversal() -> None:
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "main-1",
                    "backend/app/main.py",
                    'app.include_router(stock.router, prefix="/stock")',
                    symbol_name="create_app",
                ),
                _chunk(
                    "rt-imp",
                    "backend/app/routers/stock.py",
                    "from app.services.prediction import PredictionService\n",
                    symbol_name="imports",
                    chunk_type="imports",
                    start_line=1,
                    end_line=22,
                ),
                _chunk(
                    "rt-pred",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/prediction")\nasync def get_prediction(ticker: str):\n'
                    "    service = PredictionService()\n"
                    "    return await asyncio.to_thread(service.predict_next_day, ticker)",
                    symbol_name="get_prediction",
                    start_line=126,
                    end_line=141,
                ),
                _chunk(
                    "svc-pred",
                    "backend/app/services/prediction.py",
                    "class PredictionService:\n    def predict_next_day(self, ticker: str):\n        pass",
                    symbol_name="PredictionService.predict_next_day",
                    chunk_type="method",
                    start_line=16,
                    end_line=89,
                ),
                _chunk(
                    "svc-ai",
                    "backend/app/services/ai_analysis.py",
                    "class AIAnalysisService:\n    def analyze(self):\n        pass",
                    symbol_name="AIAnalysisService.analyze",
                    chunk_type="method",
                ),
            ]
        }
    )
    primary = {
        "ids": [["rt-pred"]],
        "documents": [[stub.repo_chunks["repo-1"][2]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][2]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace prediction endpoint",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    added_ids = res.payload["ids"][0]
    assert "svc-pred" in added_ids
    assert "svc-ai" not in added_ids
    assert any(e.relationship_type == "be_route_to_be_service" for e in res.edges)


def test_d_ui_parent_child_and_link_traversal() -> None:
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "tsconfig",
                    "tsconfig.json",
                    json.dumps({"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}),
                    chunk_type="configuration",
                ),
                _chunk(
                    "hero",
                    "src/components/dashboard/instrument-hero.tsx",
                    'export function InstrumentHero({ quote }) {\n  fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`);\n}',
                    symbol_name="InstrumentHero",
                ),
                _chunk(
                    "page-meta",
                    "src/app/(workspace)/stocks/[symbol]/page.tsx",
                    'import { InstrumentHero } from "@/components/dashboard/instrument-hero";\nexport async function generateMetadata() {}',
                    symbol_name="generateMetadata",
                    start_line=1,
                    end_line=33,
                ),
                _chunk(
                    "page-body",
                    "src/app/(workspace)/stocks/[symbol]/page.tsx",
                    "export default async function StockAnalysisPage() {\n  return <InstrumentHero quote={quote} />;\n}",
                    symbol_name="StockAnalysisPage",
                    start_line=35,
                    end_line=76,
                ),
                _chunk(
                    "search-bar",
                    "src/components/dashboard/stock-search-bar.tsx",
                    'export function StockSearchBar() { return <Link href={`/stocks/${s.symbol}`}>go</Link>; }',
                    symbol_name="StockSearchBar",
                ),
            ]
        }
    )
    # Reverse UI: component -> parent page
    primary_hero = {
        "ids": [["hero"]],
        "documents": [[stub.repo_chunks["repo-1"][1]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][1]["metadata"]]],
        "distances": [[0.2]],
    }
    res_rev = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace stock page to prediction card",
        primary_payload=primary_hero,
        response_intent="data_flow_trace",
    )
    assert "page-body" in res_rev.payload["ids"][0]
    assert any(e.relationship_type == "ui_component_to_parent_page" for e in res_rev.edges)

    # Forward <Link href="/stocks/..."> -> target page
    primary_search = {
        "ids": [["search-bar"]],
        "documents": [[stub.repo_chunks["repo-1"][4]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][4]["metadata"]]],
        "distances": [[0.2]],
    }
    res_fwd = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="What happens when a user searches for a stock symbol?",
        primary_payload=primary_search,
        response_intent="code",
    )
    assert "page-body" in res_fwd.payload["ids"][0]
    assert any(e.relationship_type == "ui_link_to_page" for e in res_fwd.edges)


def test_e_reverse_service_to_router_traversal() -> None:
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "svc-news",
                    "backend/app/services/news.py",
                    "class NewsService:\n    def fetch_news_sync(self, ticker: str):\n        pass",
                    symbol_name="NewsService.fetch_news_sync",
                    chunk_type="method",
                ),
                _chunk(
                    "main-1",
                    "backend/app/main.py",
                    'app.include_router(stock.router, prefix="/stock")',
                    symbol_name="create_app",
                ),
                _chunk(
                    "rt-imp",
                    "backend/app/routers/stock.py",
                    "from app.services.news import NewsService\n",
                    symbol_name="imports",
                    chunk_type="imports",
                ),
                _chunk(
                    "rt-news",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/news")\nasync def get_news(ticker: str, news: NewsService = Depends(get_news_service)):\n'
                    "    return await asyncio.to_thread(news.fetch_news_sync, ticker)",
                    symbol_name="get_news",
                ),
            ]
        }
    )
    primary = {
        "ids": [["svc-news"]],
        "documents": [[stub.repo_chunks["repo-1"][0]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][0]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Which files should be inspected if news sentiment stops working?",
        primary_payload=primary,
        response_intent="debugging",
    )
    assert "rt-news" in res.payload["ids"][0]
    assert any(e.relationship_type == "be_service_to_caller_route" for e in res.edges)


def test_f_false_positive_prevention() -> None:
    # Ambiguous duplicate routes + unreferenced page should NOT produce edges
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "fe-ambig",
                    "src/components/dashboard/widget.tsx",
                    'export function Widget() { fetch("/items/123"); }',
                    symbol_name="Widget",
                ),
                _chunk(
                    "rt-a",
                    "backend/app/routers/a.py",
                    '@router.get("/items/{item_id}")\nasync def get_item_a(item_id: str):\n    pass',
                    symbol_name="get_item_a",
                ),
                _chunk(
                    "rt-b",
                    "backend/app/routers/b.py",
                    '@router.get("/items/{item_id}")\nasync def get_item_b(item_id: str):\n    pass',
                    symbol_name="get_item_b",
                ),
                _chunk(
                    "page-unrelated",
                    "src/app/widget/page.tsx",
                    "export default function UnrelatedPage() { return <div />; }",
                    symbol_name="UnrelatedPage",
                ),
            ]
        }
    )
    primary = {
        "ids": [["fe-ambig"]],
        "documents": [[stub.repo_chunks["repo-1"][0]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][0]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="How does Widget work?",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    assert res.added_count == 0
    assert res.rejected_count >= 1
    assert "page-unrelated" not in res.payload["ids"][0]


def test_g_repository_isolation() -> None:
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "fe-1",
                    "src/components/hero.tsx",
                    'fetch("http://localhost:8000/stock/TCS/prediction")',
                    symbol_name="Hero",
                    repository_id="repo-1",
                ),
                # Simulate a polluted chunk with wrong repository_id inside repo-1 bucket
                _chunk(
                    "rt-other",
                    "backend/app/routers/stock.py",
                    '@router.get("/stock/{ticker}/prediction")\nasync def get_prediction():\n    pass',
                    symbol_name="get_prediction",
                    repository_id="repo-OTHER",
                ),
            ],
            "repo-OTHER": [
                _chunk(
                    "rt-other-2",
                    "backend/app/routers/stock.py",
                    '@router.get("/stock/{ticker}/prediction")\nasync def get_prediction():\n    pass',
                    symbol_name="get_prediction",
                    repository_id="repo-OTHER",
                ),
            ],
        }
    )
    primary = {
        "ids": [["fe-1"]],
        "documents": [[stub.repo_chunks["repo-1"][0]["document"]]],
        "metadatas": [[stub.repo_chunks["repo-1"][0]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace flow",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    assert res.added_count == 0
    assert "rt-other" not in res.payload["ids"][0]


def test_h_candidate_budget_enforced() -> None:
    chunks = [
        _chunk(
            "fe-1",
            "src/components/dashboard/multi.tsx",
            "\n".join(
                f'fetch("http://localhost:8000/ep{i}/run");' for i in range(6)
            ),
            symbol_name="Multi",
        )
    ]
    for i in range(6):
        chunks.append(
            _chunk(
                f"rt-{i}",
                f"backend/app/routers/r{i}.py",
                f'@router.get("/ep{i}/run")\nasync def run_{i}():\n    pass',
                symbol_name=f"run_{i}",
            )
        )
    stub = _StubSearchService({"repo-1": chunks})
    primary = {
        "ids": [["fe-1"]],
        "documents": [[chunks[0]["document"]]],
        "metadatas": [[chunks[0]["metadata"]]],
        "distances": [[0.2]],
    }
    res = CrossStackExpander(stub, max_extra_chunks=4).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace flow",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    assert res.added_count <= 4
    assert len(res.payload["ids"][0]) <= 4


def test_6c5d_multiple_parent_pages_evaluated_and_http_component_prioritized() -> None:
    """Tests A & B: Do not stop at first parent match; prefer HTTP-calling component's parent page."""
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "landing-hero",
                    "src/components/landing/landing-sections.tsx",
                    'export function LandingHero() { return <Link href="/stocks/RELIANCE">Go</Link>; }',
                    symbol_name="LandingHero",
                ),
                _chunk(
                    "hero",
                    "src/components/dashboard/instrument-hero.tsx",
                    'export function InstrumentHero({ quote }) { fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`); }',
                    symbol_name="InstrumentHero",
                ),
                _chunk(
                    "landing-page",
                    "src/app/page.tsx",
                    'import { LandingHero } from "@/components/landing/landing-sections";\nexport default function LandingPage() { return <LandingHero />; }',
                    symbol_name="LandingPage",
                ),
                _chunk(
                    "dash-page",
                    "src/app/(workspace)/dashboard/page.tsx",
                    'import { InstrumentHero } from "@/components/dashboard/instrument-hero";\nexport default function DashboardPage() { return <InstrumentHero quote={q} />; }',
                    symbol_name="DashboardPage",
                ),
                _chunk(
                    "stock-page",
                    "src/app/(workspace)/stocks/[symbol]/page.tsx",
                    'import { InstrumentHero } from "@/components/dashboard/instrument-hero";\nexport default async function StockAnalysisPage() { return <InstrumentHero quote={q} />; }',
                    symbol_name="StockAnalysisPage",
                ),
            ]
        }
    )
    primary = {
        "ids": [["landing-hero", "hero", "dash-page"]],
        "documents": [
            [
                stub.repo_chunks["repo-1"][0]["document"],
                stub.repo_chunks["repo-1"][1]["document"],
                stub.repo_chunks["repo-1"][3]["document"],
            ]
        ],
        "metadatas": [
            [
                stub.repo_chunks["repo-1"][0]["metadata"],
                stub.repo_chunks["repo-1"][1]["metadata"],
                stub.repo_chunks["repo-1"][3]["metadata"],
            ]
        ],
        "distances": [[0.15, 0.2, 0.25]],
    }
    res = CrossStackExpander(stub, max_extra_chunks=2).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace end-to-end flow on stock page",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    added_ids = res.payload["ids"][0]
    assert "stock-page" in added_ids
    assert added_ids.index("stock-page") == 0 or "landing-page" not in added_ids


def test_6c5d_coherent_budget_and_redundancy_avoidance() -> None:
    """Tests C & D: Prefer coherent diverse hops and avoid redundant same-hop saturation."""
    stub = _StubSearchService(
        {
            "repo-1": [
                _chunk(
                    "hero",
                    "src/components/dashboard/instrument-hero.tsx",
                    'export function InstrumentHero({ quote }) { fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`); }',
                    symbol_name="InstrumentHero",
                ),
                _chunk(
                    "stock-page",
                    "src/app/(workspace)/stocks/[symbol]/page.tsx",
                    'import { InstrumentHero } from "@/components/dashboard/instrument-hero";\nexport default async function StockAnalysisPage() { return <InstrumentHero quote={q} />; }',
                    symbol_name="StockAnalysisPage",
                ),
                _chunk(
                    "main-1",
                    "backend/app/main.py",
                    'app.include_router(stock.router, prefix="/stock")',
                    symbol_name="create_app",
                ),
                _chunk(
                    "rt-imp",
                    "backend/app/routers/stock.py",
                    "from app.services.prediction import PredictionService\nfrom app.services.news import NewsService\nfrom app.services.risk import RiskService\n",
                    symbol_name="imports",
                    chunk_type="imports",
                ),
                _chunk(
                    "rt-pred",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/prediction")\nasync def get_prediction(ticker: str):\n    return PredictionService().predict_next_day(ticker)',
                    symbol_name="get_prediction",
                ),
                _chunk(
                    "rt-news",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/news")\nasync def get_news(ticker: str, news: NewsService = Depends(get_news_service)):\n    return news.fetch_news_sync(ticker)',
                    symbol_name="get_news",
                ),
                _chunk(
                    "rt-risk",
                    "backend/app/routers/stock.py",
                    '@router.get("/{ticker}/risk")\nasync def get_risk(ticker: str, risk: RiskService = Depends(get_risk_service)):\n    return risk.evaluate_sync(ticker)',
                    symbol_name="get_risk",
                ),
                _chunk(
                    "svc-pred",
                    "backend/app/services/prediction.py",
                    "class PredictionService:\n    def predict_next_day(self, ticker: str):\n        pass",
                    symbol_name="PredictionService.predict_next_day",
                    chunk_type="method",
                ),
                _chunk(
                    "svc-news",
                    "backend/app/services/news.py",
                    "class NewsService:\n    def fetch_news_sync(self, ticker: str):\n        pass",
                    symbol_name="NewsService.fetch_news_sync",
                    chunk_type="method",
                ),
                _chunk(
                    "svc-risk",
                    "backend/app/services/risk.py",
                    "class RiskService:\n    def evaluate_sync(self, ticker: str):\n        pass",
                    symbol_name="RiskService.evaluate_sync",
                    chunk_type="method",
                ),
            ]
        }
    )
    primary = {
        "ids": [["hero", "rt-news", "rt-risk"]],
        "documents": [
            [
                stub.repo_chunks["repo-1"][0]["document"],
                stub.repo_chunks["repo-1"][4]["document"],
                stub.repo_chunks["repo-1"][5]["document"],
            ]
        ],
        "metadatas": [
            [
                stub.repo_chunks["repo-1"][0]["metadata"],
                stub.repo_chunks["repo-1"][4]["metadata"],
                stub.repo_chunks["repo-1"][5]["metadata"],
            ]
        ],
        "distances": [[0.2, 0.25, 0.3]],
    }
    res = CrossStackExpander(stub, max_extra_chunks=3).expand(
        repository_name="demo",
        repository_id="repo-1",
        question="Trace prediction flow on stock page",
        primary_payload=primary,
        response_intent="data_flow_trace",
    )
    added_ids = res.payload["ids"][0]
    assert set(added_ids) == {"stock-page", "rt-pred", "svc-pred"}
    assert len(res.excluded_edges) >= 1


def test_6c5d_debugging_verified_caller_survives_filter_and_constrained_packing() -> None:
    """Tests E, F, G: Verified caller-route metadata survives filtering & constrained packing."""
    from app.services.rag.context_packer import pack_context
    from app.services.rag.evidence_filter import filter_and_prioritize_evidence

    payload = {
        "ids": [["n1", "s1", "m1", "init1", "dep1", "rt_news"]],
        "documents": [
            [
                "def fetch_news_sync(self, ticker): return []",
                "def score(self, text): return 0.0",
                "export const mockNews = [" + ("x" * 200) + "];",
                "__all__ = ['NewsService']",
                "def get_sentiment_service(): return SentimentService()",
                "@router.get('/{ticker}/news')\nasync def get_news(ticker: str): return news.fetch_news_sync(ticker)",
            ]
        ],
        "metadatas": [
            [
                {"file_path": "backend/app/services/news.py", "symbol_name": "fetch_news_sync", "chunk_type": "method", "start_line": 23, "end_line": 40},
                {"file_path": "backend/app/services/sentiment.py", "symbol_name": "score", "chunk_type": "method", "start_line": 16, "end_line": 25},
                {"file_path": "src/lib/mock-data.ts", "symbol_name": "mockNews", "chunk_type": "function", "start_line": 1, "end_line": 10},
                {"file_path": "backend/app/services/__init__.py", "symbol_name": "__all__", "chunk_type": "module", "start_line": 1, "end_line": 5},
                {"file_path": "backend/app/dependencies.py", "symbol_name": "get_sentiment_service", "chunk_type": "function", "start_line": 19, "end_line": 21},
                {"file_path": "backend/app/routers/stock.py", "symbol_name": "get_news", "chunk_type": "function", "start_line": 105, "end_line": 113, "_cross_stack_verified": True},
            ]
        ],
        "distances": [[0.1, 0.15, 0.2, 0.25, 0.3, 0.18]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="Which files should be inspected if news sentiment stops working?",
        intent="debugging",
        response_intent="debugging",
    )
    filtered_files = [m["file_path"] for m in filtered["metadatas"][0]]
    assert filtered_files.index("backend/app/routers/stock.py") < filtered_files.index("src/lib/mock-data.ts")

    # Constrained budget: enough for news.py, sentiment.py, and get_news, not all 6
    packed = pack_context(
        search_results=filtered,
        max_context_chars=900,
        max_merged_chunk_chars=3600,
        default_repository="demo",
    )
    packed_files = [u.file_path for u in packed.units]
    assert "backend/app/services/news.py" in packed_files
    assert "backend/app/services/sentiment.py" in packed_files
    assert "backend/app/routers/stock.py" in packed_files
