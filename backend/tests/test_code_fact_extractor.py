import textwrap
from pathlib import Path

from app.services.rag.citation_verifier import (
    CitationValiditySummaryStatus,
    verify_citations,
)
from app.services.rag.code_fact_extractor import (
    MAX_VERIFIED_FACT_BLOCK_CHARS,
    analyze_python_dependencies,
    extract_code_facts,
    format_verified_facts_block,
    map_import_to_distribution,
)
from app.services.rag.context_packer import PackedContextResult, PackedContextUnit
from app.services.rag.cross_stack_expander import CrossStackEdge


def _unit(
    file_path: str,
    text: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    symbol_name: str = "module",
    chunk_type: str = "function",
    repository: str = "repo-1",
) -> PackedContextUnit:
    lines = text.splitlines()
    e_line = end_line if end_line is not None else start_line + max(0, len(lines) - 1)
    lang = "typescript" if file_path.endswith((".ts", ".tsx", ".js", ".jsx")) else "python"
    return PackedContextUnit(
        repository_id=repository,
        file_path=file_path,
        language=lang,
        start_line=start_line,
        end_line=e_line,
        symbol_name=symbol_name,
        chunk_type=chunk_type,
        content=text,
        rank=1,
        chunk_index=0,
    )


def test_ml_lifecycle_distinguishes_construction_training_prediction_and_no_loading():
    code = textwrap.dedent(
        """\
        from sklearn.ensemble import RandomForestRegressor

        class PredictionService:
            def predict_next_day(self, ticker: str):
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                prediction = model.predict(latest)[0]
                return prediction
        """
    )
    unit = _unit("backend/app/services/prediction.py", code, start_line=1)
    res = extract_code_facts(
        packed_units=[unit],
        question="Is the prediction model trained in real time on each request, or loaded from a pre-trained model file?",
        repository_id="repo-1",
    )
    types = [f.fact_type for f in res.verified_facts]
    assert "model_construction" in types
    assert "model_training" in types
    assert "model_prediction" in types
    assert "model_loading" not in types
    assert any("No model-loading calls" in n and "prediction.py" in n for n in res.negative_notes)


def test_actual_joblib_and_pickle_load_are_identified_as_model_loading():
    code = textwrap.dedent(
        """\
        import joblib
        import pickle

        def load_models():
            m1 = joblib.load("model.joblib")
            with open("m2.pkl", "rb") as f:
                m2 = pickle.load(f)
            return m1, m2
        """
    )
    unit = _unit("backend/app/services/loader.py", code, start_line=1)
    res = extract_code_facts(
        packed_units=[unit],
        question="Is the model loaded from a pre-trained file?",
        repository_id="repo-1",
    )
    loading_facts = [f for f in res.verified_facts if f.fact_type == "model_loading"]
    assert len(loading_facts) == 2
    assert any("joblib.load" in f.operation for f in loading_facts)
    assert any("pickle.load" in f.operation for f in loading_facts)
    assert res.negative_notes == ()


def test_fastapi_di_distinguishes_get_risk_depends_from_get_prediction_direct_instantiation():
    deps_code = textwrap.dedent(
        """\
        from functools import lru_cache

        @lru_cache
        def get_risk_service() -> RiskService:
            return RiskService()

        def get_ai_analysis_service() -> AIAnalysisService:
            return AIAnalysisService()
        """
    )
    stock_code = textwrap.dedent(
        """\
        @router.get("/{ticker}/risk")
        async def get_risk(ticker: str, risk: RiskService = Depends(get_risk_service)):
            return risk.evaluate_sync(ticker)

        @router.get("/{ticker}/prediction")
        async def get_prediction(ticker: str):
            service = PredictionService()
            return service.predict_next_day(ticker)
        """
    )
    units = [
        _unit("backend/app/dependencies.py", deps_code, start_line=1),
        _unit("backend/app/routers/stock.py", stock_code, start_line=1),
    ]
    res = extract_code_facts(
        packed_units=units,
        question="How does dependency injection work in backend/app/dependencies.py, and which router endpoint bypasses it?",
        repository_id="repo-1",
    )
    di_ops = [f.operation for f in res.verified_facts if f.fact_type == "dependency_injection"]
    direct_ops = [f.operation for f in res.verified_facts if f.fact_type == "direct_service_instantiation"]
    svc_calls = [f.operation for f in res.verified_facts if f.fact_type == "service_call"]

    assert any("get_risk uses Depends(get_risk_service)" in op for op in di_ops)
    assert any("get_risk_service (@lru_cache)" in op for op in di_ops)
    assert any("get_ai_analysis_service (no @lru_cache)" in op for op in di_ops)
    assert len(direct_ops) == 1
    assert "get_prediction bypasses Depends: instantiates PredictionService()" in direct_ops[0]
    assert not any("get_risk bypasses" in op for op in direct_ops)
    assert any("get_prediction calls PredictionService.predict_next_day" in op for op in svc_calls)


def test_dependency_manifest_analysis_maps_sklearn_excludes_stdlib_local_and_guarded():
    assert map_import_to_distribution("sklearn") == "scikit-learn"
    assert map_import_to_distribution("pydantic_settings") == "pydantic-settings"

    py_sources = {
        "backend/app/services/prediction.py": textwrap.dedent(
            """\
            import os
            import sys
            from typing import TYPE_CHECKING
            import pandas as pd
            from sklearn.ensemble import RandomForestRegressor
            from app.services.market_data import MarketDataService

            if TYPE_CHECKING:
                import mypy_extensions

            try:
                import optional_pkg
            except ImportError:
                optional_pkg = None
            """
        )
    }
    manifests = {
        "backend/requirements.txt": "fastapi>=0.115.0\npandas>=2.2.0\npydantic-settings>=2.6.0\n",
        "backend/requirements-dev.txt": "pytest>=8.0.0\n",
        "package.json": '{"dependencies": {"next": "15.0.0"}}',
    }
    facts, _ = analyze_python_dependencies(
        python_sources=py_sources,
        manifests=manifests,
        repository_id="repo-1",
    )
    confirmed = [f for f in facts if f.fact_type == "confirmed_missing_dependency"]
    possibly = [f for f in facts if f.fact_type == "possibly_missing_dependency"]

    assert len(confirmed) == 1
    assert confirmed[0].symbol == "sklearn"
    assert "scikit-learn" in confirmed[0].operation
    assert confirmed[0].start_line == 5
    # Guarded / TYPE_CHECKING are possibly_missing (probable), never confirmed_missing
    assert {f.symbol for f in possibly} == {"mypy_extensions", "optional_pkg"}
    # stdlib (os, sys), local (app), and declared (pandas) are excluded
    all_syms = {f.symbol for f in facts}
    assert not ({"os", "sys", "pandas", "app"} & all_syms)


def test_cross_stack_edge_and_exception_extraction_and_provenance():
    py_code = textwrap.dedent(
        """\
        def fetch_history_sync(self, ticker: str):
            if hist is None or hist.empty:
                raise ValueError("No OHLCV history")
            return hist
        """
    )
    ts_code = textwrap.dedent(
        """\
        async function fetchPrediction() {
          try {
            const res = await fetch(`http://localhost:8000/stock/${symbol}/prediction`);
            const data = await res.json();
          } catch (err) {
            console.error(err);
          }
        }
        """
    )
    units = [
        _unit("backend/app/services/market_data.py", py_code, start_line=56),
        _unit("src/components/dashboard/instrument-hero.tsx", ts_code, start_line=22),
    ]
    verified_edge = CrossStackEdge(
        repository_id="repo-1",
        source_file="src/components/dashboard/instrument-hero.tsx",
        source_line_range=(22, 29),
        source_symbol="InstrumentHero",
        target_file="backend/app/routers/stock.py",
        target_line_range=(126, 141),
        target_symbol="get_prediction",
        relationship_type="http_request_to_route",
        evidence="fetch(/stock/{symbol}/prediction)",
        verification_status="verified",
        confidence=0.95,
    )
    unverified_edge = CrossStackEdge(
        repository_id="repo-1",
        source_file="src/components/dashboard/instrument-hero.tsx",
        source_line_range=(22, 29),
        source_symbol="InstrumentHero",
        target_file="backend/app/routers/ai.py",
        target_line_range=(14, 25),
        target_symbol="ai_analyze",
        relationship_type="probable_link",
        evidence="weak",
        verification_status="probable",
        confidence=0.5,
    )
    other_repo_edge = CrossStackEdge(
        repository_id="repo-OTHER",
        source_file="src/components/dashboard/instrument-hero.tsx",
        source_line_range=(22, 29),
        source_symbol="Leak",
        target_file="backend/app/routers/stock.py",
        target_line_range=(1, 10),
        target_symbol="leak",
        relationship_type="http_request_to_route",
        evidence="leak",
        verification_status="verified",
        confidence=0.9,
    )

    res = extract_code_facts(
        packed_units=units,
        question="What happens if upstream yfinance fails?",
        repository_id="repo-1",
        cross_stack_edges=[verified_edge, unverified_edge, other_repo_edge],
    )
    verified_types = [f.fact_type for f in res.verified_facts]
    assert "exception_handling" in verified_types
    assert "frontend_http_request" in verified_types
    assert "cross_stack_edge" in verified_types
    # Other repo isolated out; probable edge not in verified_facts
    assert all(f.repository_id == "repo-1" for f in res.facts)
    assert not any("Leak" in f.operation for f in res.facts)
    assert not any("ai_analyze" in f.operation for f in res.verified_facts)


def test_malformed_python_file_does_not_crash_and_fact_block_stays_under_800_chars(tmp_path: Path):
    bad_file = tmp_path / "broken.py"
    bad_file.write_text("def broken(:\n    pass\n", encoding="utf-8")

    # Many valid facts to test 800-char cap
    many_lines = "\n".join(
        f"def get_svc_{i}():\n    return Svc{i}()" for i in range(40)
    )
    good_file = tmp_path / "backend" / "app" / "dependencies.py"
    good_file.parent.mkdir(parents=True, exist_ok=True)
    good_file.write_text(many_lines, encoding="utf-8")

    units = [
        _unit("broken.py", "def broken(:\n    pass\n", start_line=1),
        _unit("backend/app/dependencies.py", many_lines, start_line=1),
    ]
    res = extract_code_facts(
        packed_units=units,
        question="How does dependency injection work in dependencies.py?",
        repository_id="repo-1",
        repo_root=tmp_path,
    )
    assert any("SyntaxError" in e for e in res.errors)
    block = format_verified_facts_block(res, question="dependency injection")
    assert len(block) <= MAX_VERIFIED_FACT_BLOCK_CHARS
    assert len(block) > 0


def test_fact_citations_pass_existing_citation_verifier_unchanged():
    code = textwrap.dedent(
        """\
        from sklearn.ensemble import RandomForestRegressor

        class PredictionService:
            def predict_next_day(self, ticker: str):
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                return model.predict(latest)[0]
        """
    )
    unit = _unit("backend/app/services/prediction.py", code, start_line=1)
    packed = PackedContextResult(
        units=(unit,),
        formatted_context=code,
        context_used=1,
        sources=[{"file_path": "backend/app/services/prediction.py", "repository_id": "repo-1"}],
        budget_chars=4000,
        used_chars=len(code),
        raw_chunk_count=1,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )
    res = extract_code_facts(
        packed_units=packed.units,
        question="Is the model trained in real time?",
        repository_id="repo-1",
    )
    # Every verified fact must cite a range inside packed.units
    for f in res.verified_facts:
        assert unit.start_line <= f.start_line <= f.end_line <= unit.end_line

    # Simulated answer citing the packed handle passes verify_citations
    fit_fact = next(f for f in res.verified_facts if f.fact_type == "model_training")
    cite_handle = fit_fact.packed_handle or fit_fact.citation_handle
    answer = f"PredictionService.predict_next_day trains via model.fit(X, y) {cite_handle}."
    v = verify_citations(answer, packed)
    assert v.status == CitationValiditySummaryStatus.VALID
    assert v.valid_citation_count == 1
    assert v.invalid_citation_count == 0


def test_discover_repo_di_files_is_repository_scoped_and_excludes_tests(tmp_path: Path):
    from app.services.rag.code_fact_extractor import discover_repo_di_files

    (tmp_path / "app" / "routers").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "app" / "dependencies.py").write_text(
        "from functools import lru_cache\n@lru_cache\ndef get_svc():\n    return Svc()\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "routers" / "orders.py").write_text(
        "@router.get('/orders')\nasync def list_orders():\n    svc = OrderService()\n    return svc.list()\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "utils.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_orders.py").write_text(
        "def test_x():\n    Depends(get_svc)\n",
        encoding="utf-8",
    )

    found = discover_repo_di_files(tmp_path)
    assert found == ["app/dependencies.py", "app/routers/orders.py"]


def test_di_fact_block_prioritizes_direct_instantiation_depends_and_uncached_provider():
    deps_code = textwrap.dedent(
        """\
        from functools import lru_cache

        @lru_cache
        def get_a() -> AService:
            return AService()

        @lru_cache
        def get_b() -> BService:
            return BService()

        @lru_cache
        def get_risk_service() -> RiskService:
            return RiskService()

        def get_ai_analysis_service() -> AIAnalysisService:
            return AIAnalysisService()
        """
    )
    router_code = textwrap.dedent(
        """\
        @router.get("/{ticker}/risk")
        async def get_risk(ticker: str, risk: RiskService = Depends(get_risk_service)):
            return risk.evaluate_sync(ticker)

        @router.get("/{ticker}/prediction")
        async def get_prediction(ticker: str):
            service = PredictionService()
            return service.predict_next_day(ticker)
        """
    )
    units = [
        _unit("backend/app/dependencies.py", deps_code, start_line=1),
        _unit("backend/app/routers/orders.py", router_code, start_line=1),
    ]
    res = extract_code_facts(
        packed_units=units,
        question="How does dependency injection work in dependencies.py, and which router endpoint bypasses it?",
        repository_id="repo-1",
    )
    block = format_verified_facts_block(
        res,
        question="How does dependency injection work in dependencies.py, and which router endpoint bypasses it?",
    )
    assert len(block) <= MAX_VERIFIED_FACT_BLOCK_CHARS
    assert "get_prediction bypasses Depends: instantiates PredictionService()" in block
    assert "get_risk uses Depends(get_risk_service)" in block
    assert "get_ai_analysis_service (no @lru_cache)" in block


def test_di_facts_abstain_when_route_unit_not_packed():
    deps_code = "@lru_cache\ndef get_risk_service():\n    return RiskService()\n"
    units = [_unit("backend/app/dependencies.py", deps_code, start_line=1)]
    res = extract_code_facts(
        packed_units=units,
        question="How does dependency injection work and which endpoint bypasses it?",
        repository_id="repo-1",
    )
    assert not any(f.fact_type == "direct_service_instantiation" for f in res.verified_facts)


def test_canonical_citation_format_omits_redundant_subline_tokens():
    code = textwrap.dedent(
        """\
        from sklearn.ensemble import RandomForestRegressor

        class PredictionService:
            def predict_next_day(self, ticker: str):
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                return model.predict(latest)[0]
        """
    )
    unit = _unit("backend/app/services/prediction.py", code, start_line=1)
    res = extract_code_facts(
        packed_units=[unit],
        question="Is the model trained in real time?",
        repository_id="repo-1",
    )
    block = format_verified_facts_block(res, question="Is the model trained in real time?")
    assert "(L5)" not in block
    assert "(L6)" not in block
    assert "(L5-" not in block
    assert "[backend/app/services/prediction.py:L1-L7]" in block
    assert "constructs an untrained estimator (not pretrained weights)" in block
    assert "trains the estimator" in block


def test_q27_service_to_service_call_extraction_news_to_sentiment():
    news_code = textwrap.dedent(
        """\
        class NewsService:
            def __init__(self, default_suffix: str, sentiment: SentimentService) -> None:
                self.default_suffix = default_suffix
                self._sentiment = sentiment

            def fetch_news_sync(self, ticker: str, limit: int = 15):
                scores = self._sentiment.score(text)
                agg = self._sentiment.aggregate(compounds)
                return agg
        """
    )
    unit = _unit("backend/app/services/news.py", news_code, start_line=15)
    res = extract_code_facts(
        packed_units=[unit],
        question="Which files should be inspected if news sentiment analysis stops working?",
        repository_id="repo-1",
    )
    svc_ops = [f.operation for f in res.verified_facts if f.fact_type == "service_call"]
    assert any("NewsService.fetch_news_sync calls SentimentService.score" in op for op in svc_ops)
    assert any("NewsService.fetch_news_sync calls SentimentService.aggregate" in op for op in svc_ops)
    block = format_verified_facts_block(
        res,
        question="Which files should be inspected if news sentiment analysis stops working?",
    )
    assert len(block) <= MAX_VERIFIED_FACT_BLOCK_CHARS
    assert "NewsService.fetch_news_sync calls SentimentService.score" in block


def test_prompt_includes_inline_citation_and_verified_fact_adherence_instructions():
    from app.services.rag.prompt_service import PromptService

    ps = PromptService()
    prompt = ps.build_code_prompt(
        context="code",
        question="Is it trained?",
        verified_facts="- model.fit(...) trains the estimator [backend/app/services/prediction.py:L1-L7]",
    )
    assert "VERIFIED FACT ADHERENCE:" in prompt
    assert "do not contradict them using general assumptions" in prompt
    assert "never in a footer, invented lines, or ``` fence" in prompt
    assert "Cite inline without backticks" in prompt


def test_extract_code_facts_handles_none_start_line_for_python_and_js_ts():
    py_code = textwrap.dedent(
        """\
        from sklearn.ensemble import RandomForestRegressor

        def train_model():
            model = RandomForestRegressor(n_estimators=100)
            model.fit(X, y)
            return model
        """
    )
    ts_code = textwrap.dedent(
        """\
        export async function fetchStockQuote(ticker: string) {
          const res = await fetch(`/api/stock/quote?ticker=${ticker}`);
          return res.json();
        }
        """
    )
    py_none = PackedContextUnit(
        repository_id="repo-1",
        file_path="backend/app/services/prediction.py",
        language="python",
        start_line=None,
        end_line=None,
        symbol_name="train_model",
        chunk_type="function",
        content=py_code,
        rank=1,
        chunk_index=0,
    )
    ts_none = PackedContextUnit(
        repository_id="repo-1",
        file_path="src/lib/stock.ts",
        language="typescript",
        start_line=None,
        end_line=None,
        symbol_name="fetchStockQuote",
        chunk_type="function",
        content=ts_code,
        rank=2,
        chunk_index=0,
    )

    res_none = extract_code_facts(
        packed_units=[py_none, ts_none],
        question="How does stock prediction and quote fetching work?",
        repository_id="repo-1",
    )
    assert isinstance(res_none.verified_facts, tuple)
    assert res_none.verified_facts == ()

    py_offset = _unit("backend/app/services/prediction.py", py_code, start_line=10)
    ts_offset = _unit("src/lib/stock.ts", ts_code, start_line=20)
    res_offset = extract_code_facts(
        packed_units=[py_offset, ts_offset],
        question="How does stock prediction and quote fetching work?",
        repository_id="repo-1",
    )
    assert any(
        f.fact_type == "model_training" and f.start_line == 14
        for f in res_offset.verified_facts
    )
    assert any(
        f.fact_type == "frontend_http_request"
        and "/api/stock/quote" in f.operation
        and f.start_line == 21
        for f in res_offset.verified_facts
    )
