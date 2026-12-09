import textwrap
from unittest.mock import MagicMock

from app.services.chunking.chunk_service import ChunkService
from app.services.indexing.repository_indexing_service import (
    format_chunk_for_embedding,
    persist_chunks_in_batches,
)
from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25SearchHit
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.search.query_expansion import prepare_bm25_query


def _make_hybrid_with_hits(dense_raw: dict, bm25_hits: list[BM25SearchHit]) -> HybridSearchService:
    mock_semantic = MagicMock()
    mock_semantic.search.return_value = dense_raw
    mock_bm25 = MagicMock()
    mock_bm25.has_index.return_value = True
    mock_bm25.search.return_value = bm25_hits
    return HybridSearchService(
        semantic_search=mock_semantic,
        bm25_service=mock_bm25,
        fusion_method="rrf",
        reranker_enabled=False,
    )


def test_definition_ranked_above_repeated_mentions_and_imports():
    dense_raw = {
        "ids": [["imp_1", "mention_1", "def_1"]],
        "documents": [[
            "from app.services.prediction import predict_next_day",
            "# predict_next_day predict_next_day\nresult = predict_next_day(symbol)",
            "def predict_next_day(symbol: str):\n    return 1.0",
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "chunk_type": "imports",
                "symbol_name": "imports",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "chunk_type": "module",
                "symbol_name": "",
                "start_line": 10,
                "end_line": 12,
                "chunk_index": 1,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/prediction.py",
                "chunk_type": "function",
                "symbol_name": "predict_next_day",
                "start_line": 20,
                "end_line": 22,
                "chunk_index": 0,
            },
        ]],
        "distances": [[0.1, 0.15, 0.2]],
    }
    bm25_hits = [
        BM25SearchHit(
            chunk_id="mention_1",
            document=dense_raw["documents"][0][1],
            metadata=dense_raw["metadatas"][0][1],
            score=5.0,
        ),
        BM25SearchHit(
            chunk_id="imp_1",
            document=dense_raw["documents"][0][0],
            metadata=dense_raw["metadatas"][0][0],
            score=4.0,
        ),
        BM25SearchHit(
            chunk_id="def_1",
            document=dense_raw["documents"][0][2],
            metadata=dense_raw["metadatas"][0][2],
            score=3.5,
        ),
    ]
    hybrid = _make_hybrid_with_hits(dense_raw, bm25_hits)

    results = hybrid.search_hybrid("acme/repo", "How does predict_next_day work?", repository_id="acme/repo")
    assert results[0].chunk_id == "def_1"
    # Reference/caller chunk is still preserved in results (not dropped)
    assert "mention_1" in [r.chunk_id for r in results]
    assert results[-1].chunk_id == "imp_1"


def test_explicit_imports_query_does_not_penalize_imports_chunks():
    dense_raw = {
        "ids": [["imp_1", "def_1"]],
        "documents": [[
            "from sklearn.ensemble import RandomForestRegressor",
            "def predict_next_day(): pass",
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/prediction.py",
                "chunk_type": "imports",
                "symbol_name": "imports",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/prediction.py",
                "chunk_type": "function",
                "symbol_name": "predict_next_day",
                "start_line": 10,
                "end_line": 10,
                "chunk_index": 1,
            },
        ]],
        "distances": [[0.1, 0.2]],
    }
    bm25_hits = [
        BM25SearchHit(
            chunk_id="imp_1",
            document=dense_raw["documents"][0][0],
            metadata=dense_raw["metadatas"][0][0],
            score=5.0,
        ),
    ]
    hybrid = _make_hybrid_with_hits(dense_raw, bm25_hits)
    results = hybrid.search_hybrid(
        "acme/repo",
        "What does prediction.py import?",
        repository_id="acme/repo",
    )
    assert results[0].chunk_id == "imp_1"


def test_persist_chunks_enriches_embedding_text_while_chroma_stores_raw_content():
    raw_code = "def predict_next_day(self, symbol: str):\n    return 42.0"
    chunks = [
        {
            "id": "chunk_1",
            "repository_id": "acme/repo",
            "file_path": "backend/app/services/prediction.py",
            "file_name": "prediction.py",
            "file_extension": ".py",
            "file_category": "source_code",
            "language": "python",
            "start_line": 15,
            "end_line": 16,
            "chunk_index": 1,
            "chunk_type": "method",
            "symbol_name": "StockPredictionService.predict_next_day",
            "file_hash": "fh",
            "content_hash": "ch",
            "content": raw_code,
        }
    ]
    mock_embed = MagicMock()
    mock_embed.generate_embeddings.return_value = [[0.1, 0.2, 0.3]]
    mock_chroma = MagicMock()
    mock_chroma.get_vector_ids.return_value = []
    mock_chroma.upsert_embeddings.return_value = 1

    persist_chunks_in_batches(
        chunks=chunks,
        repository_name="repo",
        repository_id="acme/repo",
        embedding_model=mock_embed,
        chroma_service=mock_chroma,
        embedding_batch_size=16,
        vector_upsert_batch_size=16,
    )

    embedded_texts = mock_embed.generate_embeddings.call_args[0][0]
    assert len(embedded_texts) == 1
    assert "File: backend/app/services/prediction.py" in embedded_texts[0]
    assert "Language: python" in embedded_texts[0]
    assert "Type: method" in embedded_texts[0]
    assert "Symbol: StockPredictionService.predict_next_day" in embedded_texts[0]
    assert embedded_texts[0].endswith(raw_code)

    stored_docs = mock_chroma.upsert_embeddings.call_args.kwargs["documents"]
    assert stored_docs == [raw_code]


def test_split_python_class_methods_preserve_parent_class_in_embedding_text(tmp_path):
    src = textwrap.dedent(
        """\
        class StockPredictionService:
            model_name = "RandomForestRegressor"

            def first_method(self, ticker: str) -> float:
                x = ticker.upper()
                return 1.0

            def second_method(self, ticker: str, horizon: int = 5) -> float:
                y = ticker.lower()
                return float(horizon)
        """
    )
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "prediction.py").write_text(src, encoding="utf-8")

    cs = ChunkService(max_chars=180, min_chars=20, overlap_chars=0)
    res = cs.create_chunks(str(repo_dir), repository_id="acme/repo")
    method_chunks = [c for c in res["chunks"] if c["chunk_type"] == "method"]
    assert len(method_chunks) >= 2
    for ch in method_chunks:
        assert ch["symbol_name"].startswith("StockPredictionService.")
        meta = ChunkService.build_chroma_metadata(ch, "repo")
        emb_text = format_chunk_for_embedding(ch, meta)
        assert "Symbol: StockPredictionService." in emb_text
        # Raw content line count still matches start_line..end_line
        assert len(ch["content"].splitlines()) == (ch["end_line"] - ch["start_line"] + 1)


def test_bm25_aliases_expand_parameter_payload_schema_and_bypass_exact_symbols():
    plan_params = prepare_bm25_query("Give me the input parameters", enabled=True)
    assert plan_params.bypassed is False
    assert "schema" in plan_params.expanded_aliases
    assert "basemodel" in plan_params.expanded_aliases
    assert "query" in plan_params.expanded_aliases
    assert "config" in plan_params.expanded_aliases

    plan_payload = prepare_bm25_query("What is the request payload?", enabled=True)
    assert plan_payload.bypassed is False
    assert "body" in plan_payload.expanded_aliases
    assert "schema" in plan_payload.expanded_aliases

    plan_args = prepare_bm25_query("What are the function arguments?", enabled=True)
    assert plan_args.bypassed is False
    assert "args" in plan_args.expanded_aliases

    # Exact symbol/file references must still bypass expansion
    for exact_q in ("get_ohlcv()", "StockPredictionService", "routers/stock.py", "`ticker`"):
        plan_exact = prepare_bm25_query(exact_q, enabled=True)
        assert plan_exact.bypassed is True
        assert plan_exact.expanded_aliases == ()


def test_configuration_to_consumer_retrieval_respects_two_file_limit():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "backend/app/core/config.py",
        "backend/app/services/service_a.py",
        "backend/app/services/service_b.py",
        "backend/app/services/service_c.py",
        "backend/app/routers/stock.py",
    ]
    mock_search.search.return_value = {
        "ids": [["c_main"]],
        "documents": [["app = FastAPI()"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/main.py",
                "language": "python",
                "start_line": 1,
                "end_line": 1,
                "symbol_name": "app",
                "chunk_type": "module",
            }
        ]],
        "distances": [[0.1]],
    }

    retrieved_batches: list[list[str]] = []

    def _retrieve_by_files(repo_name, files, max_results=10, **kwargs):
        retrieved_batches.append(list(files))
        ids, docs, metas, dists = [], [], [], []
        for idx, fp in enumerate(files):
            ids.append(f"id_{fp}")
            if "config.py" in fp:
                docs.append("class Settings(BaseSettings):\n    API_KEY: str = ''")
            else:
                docs.append("from app.core.config import settings\nkey = settings.API_KEY")
            metas.append(
                {
                    "repository_id": "acme/repo",
                    "file_path": fp,
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "Settings" if "config.py" in fp else "use_cfg",
                    "chunk_type": "class" if "config.py" in fp else "module",
                }
            )
            dists.append(0.1 + idx * 0.01)
        return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [dists]}

    mock_search.retrieve_by_files_payload.side_effect = _retrieve_by_files
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    class _DummyLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            return LLMCompletion(
                text="`Settings` defines `API_KEY` [backend/app/core/config.py:L1-L2].",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _DummyLLM()

    res = rag.ask(
        "acme/repo",
        "Give me all input parameters and configuration settings used in this project.",
        repository_id="acme/repo",
    )

    assert ["backend/app/core/config.py"] in retrieved_batches
    consumer_calls = [b for b in retrieved_batches if "backend/app/core/config.py" not in b]
    assert len(consumer_calls) == 1
    assert len(consumer_calls[0]) <= 2
    assert "backend/app/services/service_c.py" not in consumer_calls[0]
    assert res["context_used"] >= 2



def test_generic_token_overlap_does_not_boost_unrelated_definitions():
    # `ChartService.get_stock_data` and `StockService.fetch` share generic tokens
    # ("stock", "data") with the query, while `predict_next_day` is an exact leaf match.
    dense_raw = {
        "ids": [["unrelated_compound", "partial_single", "exact_def"]],
        "documents": [[
            "def get_stock_data(): return []",
            "def fetch(): return []",
            "def predict_next_day(): return 1.0",
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/charts.py",
                "chunk_type": "method",
                "symbol_name": "ChartService.get_stock_data",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/stock.py",
                "chunk_type": "method",
                "symbol_name": "StockService.fetch",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/prediction.py",
                "chunk_type": "function",
                "symbol_name": "predict_next_day",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
        ]],
        "distances": [[0.1, 0.15, 0.2]],
    }
    bm25_hits = [
        BM25SearchHit(
            chunk_id="unrelated_compound",
            document=dense_raw["documents"][0][0],
            metadata=dense_raw["metadatas"][0][0],
            score=5.0,
        ),
        BM25SearchHit(
            chunk_id="partial_single",
            document=dense_raw["documents"][0][1],
            metadata=dense_raw["metadatas"][0][1],
            score=4.5,
        ),
        BM25SearchHit(
            chunk_id="exact_def",
            document=dense_raw["documents"][0][2],
            metadata=dense_raw["metadatas"][0][2],
            score=4.0,
        ),
    ]
    hybrid = _make_hybrid_with_hits(dense_raw, bm25_hits)

    results = hybrid.search_hybrid(
        "acme/repo",
        "How does predict_next_day use stock data?",
        repository_id="acme/repo",
    )
    assert results[0].chunk_id == "exact_def"

    # When only 1 generic token overlaps a multi-token compound symbol ("stock" in StockService.fetch),
    # it must NOT outrank a higher-RRF non-definition chunk.
    dense_partial = {
        "ids": [["higher_rrf_ref", "generic_single_overlap"]],
        "documents": [["# stock quote reference", "def fetch(): return []"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/stock.py",
                "chunk_type": "module",
                "symbol_name": "",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/services/stock.py",
                "chunk_type": "method",
                "symbol_name": "StockService.fetch",
                "start_line": 1,
                "end_line": 1,
                "chunk_index": 0,
            },
        ]],
        "distances": [[0.1, 0.2]],
    }
    bm25_partial = [
        BM25SearchHit(
            chunk_id="higher_rrf_ref",
            document=dense_partial["documents"][0][0],
            metadata=dense_partial["metadatas"][0][0],
            score=5.0,
        ),
        BM25SearchHit(
            chunk_id="generic_single_overlap",
            document=dense_partial["documents"][0][1],
            metadata=dense_partial["metadatas"][0][1],
            score=4.0,
        ),
    ]
    hybrid_partial = _make_hybrid_with_hits(dense_partial, bm25_partial)
    partial_results = hybrid_partial.search_hybrid(
        "acme/repo",
        "How does stock quote work?",
        repository_id="acme/repo",
    )
    assert partial_results[0].chunk_id == "higher_rrf_ref"


def test_broad_parameter_query_retains_config_through_filtering_and_candidate_cap():
    from app.services.rag.evidence_filter import filter_and_prioritize_evidence

    ids = [f"svc_{i}" for i in range(14)] + [f"sch_{i}" for i in range(8)] + ["cfg_1"]
    docs = [f"def helper_{i}(): pass" for i in range(14)]
    docs += [f"class Schema{i}(BaseModel):\n    x: str" for i in range(8)]
    docs += ["class Settings(BaseSettings):\n    OPENAI_API_KEY: str = ''"]
    metas = (
        [{"file_path": f"backend/app/services/s{i}.py", "chunk_type": "function"} for i in range(14)]
        + [{"file_path": f"backend/app/schemas/sc{i}.py", "chunk_type": "class"} for i in range(8)]
        + [{"file_path": "backend/app/core/config.py", "chunk_type": "class"}]
    )
    payload = {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [[0.1] * len(ids)]}

    filtered = filter_and_prioritize_evidence(
        payload,
        question="Give me all input parameters used in this project.",
        intent="parameters",
        response_intent="parameters",
    )
    out_ids = filtered["ids"][0]
    assert "cfg_1" in out_ids[:12]


def test_config_consumer_excludes_root_tests_and_recognizes_root_relative_paths():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "config/app.py",
        "tests/conftest.py",
        "test/helpers.py",
        "services/backtest_service.py",
        "services/market_data.py",
    ]
    mock_search.search.return_value = {
        "ids": [["c_main"]],
        "documents": [["app = FastAPI()"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "main.py",
                "language": "python",
                "start_line": 1,
                "end_line": 1,
                "symbol_name": "app",
                "chunk_type": "module",
            }
        ]],
        "distances": [[0.1]],
    }

    retrieved_batches: list[list[str]] = []

    def _retrieve_by_files(repo_name, files, max_results=10, **kwargs):
        retrieved_batches.append(list(files))
        ids, docs, metas, dists = [], [], [], []
        for idx, fp in enumerate(files):
            ids.append(f"id_{fp}")
            docs.append("API_KEY = os.getenv('API_KEY')" if "config" in fp else "from config.app import API_KEY")
            metas.append(
                {
                    "repository_id": "acme/repo",
                    "file_path": fp,
                    "language": "python",
                    "start_line": 1,
                    "end_line": 1,
                    "symbol_name": "cfg",
                    "chunk_type": "module",
                }
            )
            dists.append(0.1 + idx * 0.01)
        return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [dists]}

    mock_search.retrieve_by_files_payload.side_effect = _retrieve_by_files
    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    class _DummyLLM:
        provider = "ollama"
        model = "llama3.2"
        num_ctx = 8192
        SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            return LLMCompletion(
                text="`API_KEY` is configured [config/app.py:L1].",
                provider="ollama",
                model="llama3.2",
                finish_reason="stop",
                status=CompletionStatus.COMPLETED,
            )

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    rag.llm_service = _DummyLLM()

    rag.ask(
        "acme/repo",
        "Give me all input parameters and configuration settings used in this project.",
        repository_id="acme/repo",
    )

    assert ["config/app.py"] in retrieved_batches
    consumer_calls = [b for b in retrieved_batches if "config/app.py" not in b]
    assert len(consumer_calls) == 1
    assert "tests/conftest.py" not in consumer_calls[0]
    assert "test/helpers.py" not in consumer_calls[0]
    # Legitimate file containing "test" in name ("backtest_service.py") is NOT excluded
    assert "services/backtest_service.py" in consumer_calls[0]
    assert "services/market_data.py" in consumer_calls[0]
