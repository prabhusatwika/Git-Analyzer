from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest

from app.core.config import Settings, settings
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25IndexService, tokenize_code
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.search.query_expansion import (
    DEFAULT_EXPANSION_TERM_WEIGHT,
    has_exact_symbol_or_file_reference,
    prepare_bm25_query,
)
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


@pytest.fixture(autouse=True)
def reset_embedding_cache(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield


def _make_chunk(
    chunk_id: str,
    file_path: str,
    content: str,
    *,
    repository_id: str = "acme/demo",
    repository: str = "demo",
    symbol_name: str = "",
    start_line: int = 1,
    end_line: int = 10,
    chunk_index: int = 0,
    language: str = "python",
):
    return {
        "id": chunk_id,
        "repository": repository,
        "repository_id": repository_id,
        "file_path": file_path,
        "file_name": file_path.rsplit("/", 1)[-1],
        "file_extension": f".{file_path.rsplit('.', 1)[-1]}" if "." in file_path else "",
        "file_category": "source_code",
        "language": language,
        "start_line": start_line,
        "end_line": end_line,
        "chunk_index": chunk_index,
        "chunk_type": "function" if symbol_name else "block",
        "symbol_name": symbol_name,
        "file_hash": "fh",
        "content_hash": f"ch_{chunk_id}",
        "content": content,
    }


def test_bm25_query_expansion_defaults_to_disabled():
    defaults = Settings()
    assert defaults.BM25_QUERY_EXPANSION_ENABLED is False
    assert settings.BM25_QUERY_EXPANSION_ENABLED is False


def test_prepare_bm25_query_strips_scaffold_only_when_domain_terms_remain():
    plan = prepare_bm25_query("Where is authentication implemented?", enabled=True)
    assert plan.bypassed is False
    assert plan.bypass_reason is None
    assert plan.kept_tokens == ("authentication",)
    assert plan.removed_tokens == ("implemented",)
    assert plan.term_weights["authentication"] == pytest.approx(1.0)
    assert "implemented" not in plan.term_weights
    assert plan.term_weights["auth"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert plan.term_weights["oauth"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert plan.term_weights["session"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)

    # Empty, punctuation, stop-word-only, and scaffold-only queries never crash or erase meaning
    empty_plan = prepare_bm25_query("", enabled=True)
    assert empty_plan.bypassed is True
    assert empty_plan.term_weights == {}

    punct_plan = prepare_bm25_query("??? --- ()", enabled=True)
    assert punct_plan.bypassed is True
    assert punct_plan.term_weights == {}

    stop_only = prepare_bm25_query("where is the and or", enabled=True)
    assert stop_only.bypassed is True
    assert stop_only.term_weights == {}

    scaffold_only = prepare_bm25_query("Where is this implemented?", enabled=True)
    assert scaffold_only.kept_tokens == ("implemented",)
    assert scaffold_only.removed_tokens == ()
    assert scaffold_only.term_weights == {"implemented": 1.0}

    single_word = prepare_bm25_query("authentication", enabled=True)
    assert single_word.kept_tokens == ("authentication",)
    assert single_word.term_weights["authentication"] == pytest.approx(1.0)
    assert single_word.term_weights["auth"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)


@pytest.mark.parametrize(
    "query",
    [
        "Show me the implementation of generate_query_embedding",
        "Where is BM25IndexService defined?",
        "How does RAGService handle HTTPException?",
        "Where is getUserProfile implemented?",
        "Check INTERNAL_API_SECRET usage",
        "Inspect `local_embedding_service.generate_query_embedding`",
        "Where is settings.DATABASE_URL used?",
        "Explain frontend/components/chat/ChatInterface.tsx",
        "What is inside app/api/auth/[...nextauth]/route.ts?",
        "Check database.py and requirements.txt",
        "Where is Dockerfile used and configured?",
        "Inspect .env.example configuration",
    ],
)
def test_exact_symbols_and_file_targets_are_preserved_untouched(query: str):
    assert has_exact_symbol_or_file_reference(query) is not None

    plan_enabled = prepare_bm25_query(query, enabled=True)
    plan_disabled = prepare_bm25_query(query, enabled=False)

    assert plan_enabled.bypassed is True
    assert plan_enabled.expanded_aliases == ()
    assert plan_enabled.removed_tokens == ()
    assert plan_enabled.term_weights == plan_disabled.term_weights
    assert list(plan_enabled.base_tokens) == tokenize_code(query)


def test_concept_aliases_are_narrowly_scoped():
    unrelated = prepare_bm25_query("How does chunking handle markdown headings?", enabled=True)
    assert unrelated.bypassed is False
    assert unrelated.removed_tokens == ("handle",)
    assert "auth" not in unrelated.term_weights
    assert "sqlalchemy" not in unrelated.term_weights
    assert "tsx" not in unrelated.term_weights

    # Generic TS/backend "interface" query without UI context must not inject tsx/ui aliases
    backend_interface = prepare_bm25_query("What does the storage interface define?", enabled=True)
    assert "tsx" not in backend_interface.term_weights
    assert "ui" not in backend_interface.term_weights

    # Compound aliases preserve original query weight 1.0 without noisy sub-tokens
    db_plan = prepare_bm25_query("Where is the database connection configured?", enabled=True)
    assert db_plan.kept_tokens == ("database", "connection")
    assert db_plan.removed_tokens == ("configured",)
    assert db_plan.term_weights["database"] == pytest.approx(1.0)
    assert db_plan.term_weights["connection"] == pytest.approx(1.0)
    assert db_plan.term_weights["sqlalchemy"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert db_plan.term_weights["database_url"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert db_plan.term_weights["create_engine"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert db_plan.term_weights["config"] == pytest.approx(DEFAULT_EXPANSION_TERM_WEIGHT)
    assert "url" not in db_plan.term_weights
    assert "create" not in db_plan.term_weights


def test_bm25_disabled_vs_enabled_nl_retrieval_and_existing_index_compatibility(
    tmp_path, monkeypatch
):
    # Index is built BEFORE expansion is enabled — must remain 100% compatible without re-indexing.
    monkeypatch.setattr(settings, "BM25_QUERY_EXPANSION_ENABLED", False)
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")

    chunks = [
        # Decoy docs matching conversational scaffold words (NotImplementedError / isAuthConfigured)
        _make_chunk(
            "c_decoy_notimpl",
            "backend/app/services/base_repo.py",
            (
                "class BaseRepository:\n"
                "    def sync(self):\n"
                "        raise NotImplementedError('stub')\n"
            ),
            symbol_name="BaseRepository.sync",
        ),
        _make_chunk(
            "c_auth_route",
            "frontend/src/app/api/auth/[...nextauth]/route.ts",
            (
                "import NextAuth from 'next-auth';\n"
                "import GitHubProvider from 'next-auth/providers/github';\n"
                "export const authOptions = {\n"
                "  providers: [GitHubProvider({})],\n"
                "  session: { strategy: 'jwt' },\n"
                "};\n"
            ),
            symbol_name="authOptions",
            language="typescript",
        ),
        _make_chunk(
            "c_decoy_env_server",
            "frontend/src/lib/env.server.ts",
            (
                "export function isAuthConfigured(): boolean {\n"
                "  return Boolean(process.env.GITHUB_CLIENT_ID);\n"
                "}\n"
            ),
            symbol_name="isAuthConfigured",
            language="typescript",
        ),
        _make_chunk(
            "c_db_session",
            "backend/app/db/session.py",
            (
                "from sqlalchemy import create_engine\n"
                "from sqlalchemy.orm import sessionmaker\n"
                "engine = create_engine(settings.DATABASE_URL)\n"
                "SessionLocal = sessionmaker(bind=engine)\n"
            ),
            symbol_name="SessionLocal",
        ),
        _make_chunk(
            "c_decoy_types",
            "frontend/src/types/chat.ts",
            "export interface ChatResponse {\n  answer: string;\n  connection?: string;\n}\n",
            symbol_name="ChatResponse",
            language="typescript",
        ),
        _make_chunk(
            "c_chat_tsx",
            "frontend/src/components/chat/ChatPanel.tsx",
            (
                "'use client';\n"
                "import React from 'react';\n"
                "export function ChatPanel(props: ChatPanelProps) {\n"
                "  return <section className='chat-ui'>Chat</section>;\n"
                "}\n"
            ),
            symbol_name="ChatPanel",
            language="tsx",
        ),
    ]

    bm25.build_index("acme/demo", "demo", chunks)
    # Build second repo index to prove repository isolation stays strict
    bm25.build_index(
        "acme/other",
        "other",
        [
            _make_chunk(
                "c_other_auth",
                "other/auth.py",
                "def oauth_login_session(): return 'other-repo'\n",
                repository_id="acme/other",
                repository="other",
            )
        ],
    )

    # 1. With expansion disabled, NL auth misses route.ts (no literal auth/impl tokens)
    baseline_auth = bm25.search("acme/demo", "Where is authentication implemented?", top_k=3)
    assert baseline_auth and baseline_auth[0].chunk_id == "c_decoy_notimpl"

    # Explicit override off still matches default disabled behavior bit-for-bit
    explicit_off = bm25.search(
        "acme/demo",
        "Where is authentication implemented?",
        top_k=3,
        query_expansion_enabled=False,
    )
    assert explicit_off == baseline_auth

    # 2. Enable via setting dynamically WITHOUT rebuilding the existing SQLite index
    monkeypatch.setattr(settings, "BM25_QUERY_EXPANSION_ENABLED", True)

    expanded_auth = bm25.search("acme/demo", "Where is authentication implemented?", top_k=3)
    assert expanded_auth and expanded_auth[0].chunk_id == "c_auth_route"
    assert all(hit.metadata.get("repository_id") == "acme/demo" for hit in expanded_auth)

    expanded_db = bm25.search("acme/demo", "Where is the database connection configured?", top_k=3)
    assert expanded_db and expanded_db[0].chunk_id == "c_db_session"

    expanded_ui = bm25.search(
        "acme/demo",
        "Which component renders the repository chat interface?",
        top_k=3,
    )
    assert expanded_ui and expanded_ui[0].chunk_id == "c_chat_tsx"

    # 3. Exact symbol query remains unaffected between disabled and enabled
    sym_disabled = bm25.search(
        "acme/demo",
        "isAuthConfigured",
        top_k=3,
        query_expansion_enabled=False,
    )
    sym_enabled = bm25.search(
        "acme/demo",
        "isAuthConfigured",
        top_k=3,
        query_expansion_enabled=True,
    )
    assert sym_disabled == sym_enabled
    assert sym_enabled[0].chunk_id == "c_decoy_env_server"

    # 4. Deterministic tie-breaking preserved on equal scores
    bm25.build_index(
        "acme/ties",
        "ties",
        [
            _make_chunk("t2", "b_file.py", "def alpha(): pass\n", repository_id="acme/ties"),
            _make_chunk("t1", "a_file.py", "def alpha(): pass\n", repository_id="acme/ties"),
        ],
    )
    tie_hits = bm25.search("acme/ties", "Where is alpha implemented?", top_k=5)
    assert [h.chunk_id for h in tie_hits] == ["t1", "t2"]


def test_dense_embedding_reranker_and_llm_prompt_receive_raw_unmodified_query(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "BM25_QUERY_EXPANSION_ENABLED", True)
    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)

    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for _text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            vec[0] = 1.0
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_model = MagicMock()
    fake_model.encode.side_effect = _encode
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        lambda model_name: fake_model,
    )

    emb_service = LocalEmbeddingService()
    query_emb_spy = MagicMock(wraps=emb_service.generate_query_embedding)
    emb_service.generate_query_embedding = query_emb_spy

    chroma = ChromaService(
        client=chromadb.EphemeralClient(),
        collection_name=f"test_{tmp_path.name}",
    )
    monkeypatch.setattr(
        "app.services.search.semantic_search_service.ChromaService",
        lambda: chroma,
    )
    monkeypatch.setattr(settings, "PROFILE_STORAGE_DIR", str(tmp_path / "profiles"))
    sem = SemanticSearchService()
    sem.embedding_model = emb_service
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")

    chunk = _make_chunk(
        "c_auth",
        "src/auth/providers.ts",
        "export const oauthProviders = ['github'];\n",
        symbol_name="oauthProviders",
        language="typescript",
    )
    chroma.upsert_embeddings(
        ids=[chunk["id"]],
        documents=[chunk["content"]],
        embeddings=[emb_service.generate_embedding(chunk["content"])],
        metadatas=[
            {
                "repository": "demo",
                "repository_id": "acme/demo",
                "file_path": chunk["file_path"],
                "start_line": 1,
                "end_line": 2,
                "chunk_index": 0,
                "language": "typescript",
            }
        ],
    )
    bm25.build_index("acme/demo", "demo", [chunk])

    fake_reranker = MagicMock()
    fake_reranker.rerank.side_effect = lambda q, results, top_k=None: results[:top_k]

    hybrid = HybridSearchService(
        semantic_search=sem,
        bm25_service=bm25,
        reranker_service=fake_reranker,
        reranker_enabled=True,
        bm25_query_expansion_enabled=True,
    )

    raw_question = "Where is authentication implemented?"
    rag = RAGService(search_service=hybrid)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "Authentication providers live in `src/auth/providers.ts`."
    )

    response = rag.ask("acme/demo", raw_question)
    assert "providers.ts" in response["answer"]

    # Dense embedding received ONLY the raw unmodified question (BGE prefix is applied internally)
    query_emb_spy.assert_called_once_with(raw_question)
    encoded_query = fake_model.encode.call_args_list[-1].args[0]
    assert encoded_query.startswith(settings.BGE_QUERY_PREFIX)
    assert encoded_query.endswith(raw_question)
    assert "nextauth" not in encoded_query

    # Reranker received ONLY the raw unmodified question
    assert fake_reranker.rerank.call_count == 1
    assert fake_reranker.rerank.call_args.args[0] == raw_question

    # LLM prompt received ONLY the raw unmodified question
    llm_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert raw_question in llm_prompt
    assert "nextauth" not in llm_prompt
