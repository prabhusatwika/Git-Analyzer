from types import SimpleNamespace
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.schemas.chat import ChatResponse
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.rag.file_detector import FileDetector
from app.services.rag.question_classifier import QuestionClassifier
from app.services.rag.rag_service import RAGService, _merge_payloads
from app.services.search.bm25_service import BM25IndexService
from app.services.search.hybrid_search_service import HybridSearchResult, HybridSearchService
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


@pytest.fixture(autouse=True)
def reset_embedding_cache(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _deterministic_encoder():
    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            low = text.lower()
            if "authentication" in low or "oauth" in low or "login" in low:
                vec[0] = 1.0
            elif "database" in low or "sqlalchemy" in low:
                vec[1] = 1.0
            else:
                vec[(len(low) % 40) + 10] = 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_model = MagicMock()
    fake_model.encode.side_effect = _encode
    return fake_model


def test_file_detector_nested_paths_brackets_specials_and_extensions():
    detector = FileDetector()

    assert (
        detector.detect("Explain frontend/src/app/dashboard/ai-chat/page.tsx")
        == "frontend/src/app/dashboard/ai-chat/page.tsx"
    )
    assert (
        detector.detect(r"Check backend\app\core\config.py please")
        == "backend/app/core/config.py"
    )
    assert (
        detector.detect("How does frontend/src/app/api/auth/[...nextauth]/route.ts work?")
        == "frontend/src/app/api/auth/[...nextauth]/route.ts"
    )

    multi = detector.detect_all(
        "Compare Dockerfile, requirements.txt, .gitignore, .env.example, "
        "backend/pyproject.toml, schema.sql, styles.scss, app.css, index.html, "
        "main.rs, deploy.sh, next.config.mjs, and client.mts."
    )
    assert multi == [
        "Dockerfile",
        "requirements.txt",
        ".gitignore",
        ".env.example",
        "backend/pyproject.toml",
        "schema.sql",
        "styles.scss",
        "app.css",
        "index.html",
        "main.rs",
        "deploy.sh",
        "next.config.mjs",
        "client.mts",
    ]


def test_file_detector_manifest_resolution_ambiguity_and_extensionless():
    detector = FileDetector()
    manifest = [
        "backend/app/core/database.py",
        "backend/app/core/config.py",
        "frontend/src/app/page.tsx",
        "frontend/src/app/login/page.tsx",
        "frontend/src/app/dashboard/ai-chat/page.tsx",
        "infrastructure/docker/Dockerfile",
        "README.md",
    ]

    # Duplicate basenames report ambiguity instead of choosing arbitrarily
    ambig_report = detector.analyze("Explain page.tsx", indexed_files=manifest)
    assert ambig_report.resolved_files == ()
    assert ambig_report.ambiguous_matches == {
        "page.tsx": (
            "frontend/src/app/dashboard/ai-chat/page.tsx",
            "frontend/src/app/login/page.tsx",
            "frontend/src/app/page.tsx",
        )
    }

    # Explicit nested/suffix path resolves unambiguously
    exact_report = detector.analyze(
        "Explain dashboard/ai-chat/page.tsx",
        indexed_files=manifest,
    )
    assert exact_report.resolved_files == ("frontend/src/app/dashboard/ai-chat/page.tsx",)
    assert exact_report.ambiguous_matches == {}

    # Extensionless path and explicitly file-framed stem resolve cleanly
    extless_path = detector.analyze(
        "Show backend/app/core/database",
        indexed_files=manifest,
    )
    assert extless_path.resolved_files == ("backend/app/core/database.py",)

    extless_framed = detector.analyze(
        "Explain the database file and Dockerfile",
        indexed_files=manifest,
    )
    assert set(extless_framed.resolved_files) == {
        "backend/app/core/database.py",
        "infrastructure/docker/Dockerfile",
    }

    # Natural-language question containing "database" must NOT trigger false file detection
    nl_report = detector.analyze(
        "Where is the database connection configured?",
        indexed_files=manifest,
    )
    assert nl_report.is_file_specific is False
    assert nl_report.resolved_files == ()

    # Function and class symbols are tracked separately and not misclassified as files
    sym_report = detector.analyze(
        "Show me the implementation of generate_query_embedding and "
        "IndexingBatchError; check self.go()",
        indexed_files=manifest,
    )
    assert sym_report.is_file_specific is False
    assert sym_report.resolved_files == ()
    assert sym_report.unresolved_files == ()
    assert "generate_query_embedding" in sym_report.symbol_identifiers
    assert "IndexingBatchError" in sym_report.symbol_identifiers


def test_file_detector_routes_framework_name_and_resolves_explicit_javascript_paths():
    detector = FileDetector()
    architecture_question = (
        "Describe the overall architecture supported by indexed files, including how the "
        "Next.js frontend relates to the FastAPI backend. Cite evidence."
    )

    framework_report = detector.analyze(
        architecture_question,
        indexed_files=["src/app.js", "backend/main.py"],
    )
    assert framework_report.raw_candidates == ()
    assert framework_report.unresolved_files == ()
    assert framework_report.is_file_specific is False

    for path in ("src/app.js", "backend/main.py"):
        report = detector.analyze(f"Explain {path}", indexed_files=[path])
        assert report.resolved_files == (path,)
        assert report.unresolved_files == ()


def test_question_classifier_boundary_aware_extensions_and_specials():
    classifier = QuestionClassifier()

    assert classifier.classify("Does example.com work with mypy?") == "code"
    assert classifier.classify("Show me generate_query_embedding and ChromaService") == "code"
    assert classifier.classify("Where is authentication implemented?") == "code"
    assert classifier.classify("Explain backend/pyproject.toml") == "file"
    assert classifier.classify("What is in Dockerfile and .gitignore?") == "file"
    assert classifier.classify("Explain schema.sql") == "file"
    assert classifier.classify("Explain styles.scss") == "file"
    assert (
        classifier.classify("How do chat.py and rag_service.py interact in architecture?")
        == "architecture"
    )


def test_filter_results_by_file_prevents_suffix_collision_and_handles_ambiguity():
    search_results = {
        "ids": [["id_schema", "id_a", "id_page1", "id_page2"]],
        "documents": [["schema code", "a module code", "root page", "login page"]],
        "metadatas": [
            [
                {"file_path": "backend/app/schemas/schema.py", "repository_id": "acme/demo"},
                {"file_path": "backend/app/a.py", "repository_id": "acme/demo"},
                {"file_path": "frontend/src/app/page.tsx", "repository_id": "acme/demo"},
                {"file_path": "frontend/src/app/login/page.tsx", "repository_id": "acme/demo"},
            ]
        ],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
        "scores": [[0.9, 0.8, 0.7, 0.6]],
    }

    hybrid = HybridSearchService(semantic_search=MagicMock(), bm25_service=MagicMock())

    # No suffix collision: "a.py" matches ONLY backend/app/a.py, NOT schema.py
    only_a = hybrid.filter_results_by_file(search_results, "a.py")
    assert only_a["ids"] == [["id_a"]]
    assert only_a["metadatas"][0][0]["file_path"] == "backend/app/a.py"

    # Ambiguous bare basename inside results returns empty rather than guessing
    ambig = hybrid.filter_results_by_file(search_results, "page.tsx")
    assert ambig["documents"] == [[]]

    # Nested Windows or POSIX path selects exact file unambiguously
    login = hybrid.filter_results_by_file(search_results, r"login\page.tsx")
    assert login["ids"] == [["id_page2"]]

    # Multiple targets supported cleanly
    multi = hybrid.filter_results_by_file(
        search_results,
        ["a.py", "frontend/src/app/page.tsx"],
    )
    assert multi["ids"] == [["id_a", "id_page1"]]

    # Repository isolation enforced when repository_id passed
    wrong_repo = hybrid.filter_results_by_file(
        search_results,
        "a.py",
        repository_id="other/demo",
    )
    assert wrong_repo["documents"] == [[]]


def test_direct_targeted_retrieval_bypassing_topk_multi_file_fairness_and_isolation(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"

    # Create a large file (many chunks) + small target file + decoy files in repo A
    big_content = "\n\n".join(
        f"def helper_fn_{i}(x: int) -> int:\n    return x + {i}\n"
        for i in range(18)
    )
    _write(repo_a / "backend/large.py", big_content)
    _write(
        repo_a / "backend/rare_target.py",
        "def obscure_anchor_logic():\n    return 'repo_a_secret_anchor'\n",
    )
    _write(
        repo_a / "frontend/src/app/api/auth/[...nextauth]/route.ts",
        "export async function GET() { return new Response('ok'); }\n",
    )
    _write(repo_a / "infrastructure/docker/Dockerfile", "FROM python:3.12-slim\n")

    # Same-named repository from different owner to verify strict repository isolation
    _write(
        repo_b / "backend/rare_target.py",
        "def obscure_anchor_logic():\n    return 'repo_b_different_owner'\n",
    )

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_targeted_retrieval",
        upsert_batch_size=16,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=180, min_chars=40, overlap_chars=0),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_a), repository_id="alice/app")
    indexer.index_repository(str(repo_b), repository_id="bob/app")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=4,
    )

    # Fair multi-file retrieval: large.py has many chunks, yet rare_target.py & route.ts
    # are still guaranteed coverage within max_results=4.
    merged = hybrid.retrieve_chunks_for_files(
        "alice/app",
        [
            "backend/large.py",
            "backend/rare_target.py",
            "frontend/src/app/api/auth/[...nextauth]/route.ts",
        ],
        repository_id="alice/app",
        max_results=4,
    )
    merged_paths = {r.metadata["file_path"] for r in merged}
    assert merged_paths == {
        "backend/large.py",
        "backend/rare_target.py",
        "frontend/src/app/api/auth/[...nextauth]/route.ts",
    }
    for hit in merged:
        assert hit.metadata["repository_id"] == "alice/app"
        assert "start_line" in hit.metadata and hit.metadata["start_line"] >= 1
        assert "end_line" in hit.metadata and hit.metadata["end_line"] >= hit.metadata["start_line"]
        assert "chunk_type" in hit.metadata

    # Direct retrieval preserves alice/app isolation vs bob/app
    bob_hits = hybrid.retrieve_chunks_for_files(
        "bob/app",
        ["backend/rare_target.py"],
        repository_id="bob/app",
    )
    assert len(bob_hits) == 1
    assert "repo_b_different_owner" in bob_hits[0].document
    assert "repo_a_secret_anchor" not in bob_hits[0].document


def test_rag_service_targeted_missing_empty_ambiguous_multi_and_nl_flows(
    tmp_path,
    monkeypatch,
):
    encoded_queries: list[str] = []
    encoder = _deterministic_encoder()

    def _spy_encode(texts, batch_size=None, normalize_embeddings=True):
        if isinstance(texts, str):
            encoded_queries.append(texts)
        return encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
        )

    fake_model = MagicMock()
    fake_model.encode.side_effect = _spy_encode
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo_dir = tmp_path / "repo"
    _write(
        repo_dir / "backend/app/auth.py",
        "def verify_oauth_token(tok: str) -> bool:\n    return bool(tok)\n",
    )
    _write(
        repo_dir / "backend/app/empty_mod.py",
        "",  # Exists in repo directory / profile (skipped for having 0 chunks)
    )
    _write(
        repo_dir / "frontend/src/app/page.tsx",
        "export default function HomePage() { return null; }\n",
    )
    _write(
        repo_dir / "frontend/src/app/login/page.tsx",
        "export default function LoginPage() { return null; }\n",
    )
    _write(repo_dir / "backend/pyproject.toml", "[tool.ruff]\nline-length = 100\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_rag_phase2c4_2",
        upsert_batch_size=16,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_dir), repository_id="acme/rag-files")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma

    observed_bm25_queries: list[str] = []
    orig_bm25_search = bm25.search

    def _spy_bm25(*args, **kwargs):
        q = kwargs.get("query") if "query" in kwargs else args[1]
        observed_bm25_queries.append(q)
        return orig_bm25_search(*args, **kwargs)

    monkeypatch.setattr(bm25, "search", _spy_bm25)

    observed_rerank_queries: list[str] = []
    fake_reranker = MagicMock()

    def _spy_rerank(query, candidates, *, top_k=None):
        observed_rerank_queries.append(query)
        return candidates[: (len(candidates) if top_k is None else top_k)]

    fake_reranker.rerank.side_effect = _spy_rerank

    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_service=fake_reranker,
        reranker_enabled=True,
    )

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Grounded answer."

    # 1. Missing file: explicit unresolved message, no silent fallback, LLM not invoked
    missing_res = rag.ask("acme/rag-files", "Explain backend/app/does_not_exist.py")
    assert missing_res["context_used"] == 0
    assert missing_res["sources"] == []
    assert "not list" in missing_res["answer"].lower()
    assert (
        "absence cannot be established" in missing_res["answer"].lower()
        or "freshness against the current repository has not been checked"
        in missing_res["answer"].lower()
    )
    assert "does_not_exist.py" in missing_res["answer"]
    rag.llm_service.generate_answer.assert_not_called()

    # 2. Ambiguous basename: lists candidate paths cleanly, no silent guess
    ambig_res = rag.ask("acme/rag-files", "What does page.tsx render?")
    assert ambig_res["context_used"] == 0
    assert ambig_res["sources"] == []
    assert "frontend/src/app/page.tsx" in ambig_res["answer"]
    assert "frontend/src/app/login/page.tsx" in ambig_res["answer"]

    # 3. Unindexed / empty existing file (empty_mod.py in DirectoryNode without chunks):
    #    must distinguish existing-empty file from missing file.
    empty_res = rag.ask("acme/rag-files", "Explain backend/app/empty_mod.py")
    assert empty_res["context_used"] == 0
    assert empty_res["sources"] == []
    assert "exist in the repository" in empty_res["answer"].lower()
    assert "no indexed chunks" in empty_res["answer"].lower()

    # 3b. Partial suffix path disambiguates multiple page.tsx files cleanly
    suffix_res = rag.ask("acme/rag-files", "Inspect login/page.tsx")
    assert suffix_res["context_used"] == 1
    suffix_sources = {src["file_path"] for src in suffix_res["sources"]}
    assert suffix_sources == {"frontend/src/app/login/page.tsx"}

    # 4. Direct targeted TOML + multi-file retrieval
    multi_res = rag.ask(
        "acme/rag-files",
        "Show backend/pyproject.toml and backend/app/auth.py",
    )
    assert multi_res["context_used"] == 2
    source_paths = {src["file_path"] for src in multi_res["sources"]}
    assert source_paths == {"backend/pyproject.toml", "backend/app/auth.py"}

    # 5. Natural-language query uses hybrid RRF, keeps BGE prefix enabled for dense,
    #    and passes raw unmodified query to BM25 and reranker.
    encoded_queries.clear()
    observed_bm25_queries.clear()
    observed_rerank_queries.clear()

    nl_query = "Where is authentication implemented?"
    nl_res = rag.ask("acme/rag-files", nl_query)
    assert nl_res["context_used"] >= 1
    assert settings.BGE_QUERY_PREFIX_ENABLED is True
    assert encoded_queries == [f"{DEFAULT_BGE_QUERY_PREFIX}{nl_query}"]
    assert observed_bm25_queries == [nl_query]
    assert observed_rerank_queries == [nl_query]

    # 6. Architecture query naming multiple files keeps hybrid context + targeted files
    arch_res = rag.ask(
        "acme/rag-files",
        "Explain the architecture of backend/app/auth.py and frontend/src/app/login/page.tsx",
    )
    arch_paths = {src["file_path"] for src in arch_res["sources"]}
    assert "backend/app/auth.py" in arch_paths
    assert "frontend/src/app/login/page.tsx" in arch_paths


@pytest.mark.parametrize(
    "conceptual_question",
    [
        # Exact nl15 question that previously triggered false ambiguity on `repository`
        (
            "How are repository files filtered to skip binaries, secrets, "
            "and ignored directories before indexing?"
        ),
        "Which repository file handles public repository cloning?",
        "Explain the repository file and schema relationship.",
        "Where are database files configured in this backend?",
        "Which database file handles PostgreSQL connections?",
        "What database file format is used for local storage?",
        "How are component files structured and rendered in the dashboard?",
        "What does the service module do during indexing?",
        "How do repository, database, component, and service modules interact?",
        "How do `repository`, `database`, `component`, and `service` layers connect?",
    ],
)
def test_file_detector_ignores_conceptual_words_overlapping_basenames(
    conceptual_question: str,
):
    detector = FileDetector()
    manifest = [
        "backend/app/models/repository.py",
        "backend/app/schemas/repository.py",
        "backend/app/core/database.py",
        "backend/app/services/service.py",
        "frontend/src/components/component.tsx",
        "frontend/src/app/dashboard/component.tsx",
    ]

    report = detector.analyze(conceptual_question, indexed_files=manifest)
    assert report.is_file_specific is False, conceptual_question
    assert report.raw_candidates == ()
    assert report.resolved_files == ()
    assert report.ambiguous_matches == {}
    assert report.unresolved_files == ()


def test_file_detector_and_rag_nl15_vs_explicit_ambiguous_full_path_and_missing(
    tmp_path,
    monkeypatch,
):
    detector = FileDetector()
    manifest = [
        "backend/app/models/repository.py",
        "backend/app/schemas/repository.py",
        "backend/app/core/database.py",
        "backend/app/services/parser/file_parser.py",
    ]

    explicit_ambig = detector.analyze("Explain repository.py", indexed_files=manifest)
    assert explicit_ambig.is_file_specific is True
    assert explicit_ambig.resolved_files == ()
    assert explicit_ambig.ambiguous_matches == {
        "repository.py": (
            "backend/app/models/repository.py",
            "backend/app/schemas/repository.py",
        )
    }

    explicit_full = detector.analyze(
        "Explain backend/app/models/repository.py",
        indexed_files=manifest,
    )
    assert explicit_full.is_file_specific is True
    assert explicit_full.resolved_files == ("backend/app/models/repository.py",)
    assert explicit_full.ambiguous_matches == {}

    explicit_missing = detector.analyze(
        "Explain nonexistent_repository.py",
        indexed_files=manifest,
    )
    assert explicit_missing.is_file_specific is True
    assert explicit_missing.resolved_files == ()
    assert explicit_missing.unresolved_files == ("nonexistent_repository.py",)

    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    repo_dir = tmp_path / "repo_nl15"
    _write(
        repo_dir / "backend/app/models/repository.py",
        "class Repository:\n    id: int\n    name: str\n",
    )
    _write(
        repo_dir / "backend/app/schemas/repository.py",
        "class RepositorySchema:\n    name: str\n",
    )
    _write(
        repo_dir / "backend/app/core/database.py",
        "def get_db():\n    return 'sqlalchemy_session'\n",
    )
    _write(
        repo_dir / "backend/app/services/parser/file_parser.py",
        (
            "IGNORED_DIRECTORIES = {'.git', 'node_modules'}\n"
            "def filter_repository_files(paths):\n"
            '    """Skip binaries, secrets, and ignored directories before indexing."""\n'
            "    return [p for p in paths if not p.startswith('.git')]\n"
        ),
    )

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_nl15_false_ambiguity",
        upsert_batch_size=16,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_dir), repository_id="acme/nl15")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(semantic_search=semantic, bm25_service=bm25)

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Grounded nl15 answer."

    # 1. Exact nl15 conceptual question must NOT trigger ambiguity and MUST retrieve context
    nl15_question = (
        "How are repository files filtered to skip binaries, secrets, "
        "and ignored directories before indexing?"
    )
    assert QuestionClassifier().classify(nl15_question) == "code"
    nl15_res = rag.ask("acme/nl15", nl15_question)
    assert nl15_res["context_used"] >= 1
    assert any(
        src["file_path"] == "backend/app/services/parser/file_parser.py"
        for src in nl15_res["sources"]
    )
    rag.llm_service.generate_answer.assert_called_once()

    # 2. Explicit ambiguous filename `repository.py` still reports all candidates & refuses to guess
    rag.llm_service.generate_answer.reset_mock()
    ambig_res = rag.ask("acme/nl15", "Explain repository.py")
    assert ambig_res["context_used"] == 0
    assert ambig_res["sources"] == []
    assert "backend/app/models/repository.py" in ambig_res["answer"]
    assert "backend/app/schemas/repository.py" in ambig_res["answer"]
    rag.llm_service.generate_answer.assert_not_called()

    # 3. Explicit full path resolves unambiguously via targeted retrieval
    exact_res = rag.ask("acme/nl15", "Explain backend/app/models/repository.py")
    assert exact_res["context_used"] == 1
    assert {src["file_path"] for src in exact_res["sources"]} == {
        "backend/app/models/repository.py"
    }
    rag.llm_service.generate_answer.assert_called_once()

    # 4. Nonexistent explicit filename returns explicit missing message without fallback
    rag.llm_service.generate_answer.reset_mock()
    missing_res = rag.ask("acme/nl15", "What does nonexistent_repository.py do?")
    assert missing_res["context_used"] == 0
    assert missing_res["sources"] == []
    assert "not list" in missing_res["answer"].lower()
    assert (
        "absence cannot be established" in missing_res["answer"].lower()
        or "freshness against the current repository has not been checked"
        in missing_res["answer"].lower()
    )
    assert "nonexistent_repository.py" in missing_res["answer"]
    rag.llm_service.generate_answer.assert_not_called()

    # 5. Exact symbol query continues working without false file ambiguity
    sym_res = rag.ask("acme/nl15", "Show me filter_repository_files")
    assert sym_res["context_used"] >= 1
    assert any(
        src["file_path"] == "backend/app/services/parser/file_parser.py"
        for src in sym_res["sources"]
    )


def _build_synthetic_chunks(
    *,
    repository_id: str,
    repository_name: str,
    file_path: str,
    spans: list[tuple[int, int]],
    id_prefix: str,
    content_prefix: str = "def fn",
) -> list[dict]:
    file_name = file_path.rsplit("/", 1)[-1]
    rows: list[dict] = []
    for idx, (start_line, end_line) in enumerate(spans):
        rows.append(
            {
                "id": f"{id_prefix}_{idx}",
                "repository": repository_name,
                "repository_id": repository_id,
                "file_path": file_path,
                "file_name": file_name,
                "file_extension": ".py",
                "file_category": "source_code",
                "language": "python",
                "start_line": start_line,
                "end_line": end_line,
                "chunk_index": idx,
                "chunk_type": "function",
                "symbol_name": f"{content_prefix}_{idx}",
                "file_hash": f"fh_{id_prefix}",
                "content_hash": f"ch_{id_prefix}_{idx}",
                "content": (
                    f"def {content_prefix}_{idx}():\n"
                    f"    return '{id_prefix}_chunk_{idx}_L{start_line}_{end_line}'\n"
                ),
            }
        )
    return rows


def _upsert_synthetic_chunks(
    chroma: ChromaService,
    emb: LocalEmbeddingService,
    chunks: list[dict],
) -> None:
    embeddings = emb.generate_embeddings([c["content"] for c in chunks])
    metadata_keys = (
        "repository",
        "repository_id",
        "file_path",
        "file_name",
        "file_extension",
        "file_category",
        "language",
        "start_line",
        "end_line",
        "chunk_index",
        "chunk_type",
        "symbol_name",
    )
    chroma.upsert_embeddings(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["content"] for c in chunks],
        metadatas=[{k: c[k] for k in metadata_keys} for c in chunks],
    )


def test_q6a_single_file_15_chunks_ceiling_omissions_and_list_compatibility(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    defaults = Settings()
    assert defaults.RAG_TARGETED_MAX_CHUNKS >= 30
    assert defaults.RAG_TARGETED_MAX_CHUNKS == 30
    for invalid in (
        {"RAG_TARGETED_MAX_CHUNKS": 0},
        {"RAG_TARGETED_MAX_CHUNKS": -5},
        {"RAG_TARGETED_MAX_CHUNKS": 201},
        {"RAG_TARGETED_MAX_CHUNKS": True},
    ):
        with pytest.raises(ValidationError):
            Settings(**invalid)

    # Audit Q6a example: chart_data.py with 15 chunks (L1-L212, tail chunks 12-14 -> L157-L212).
    # Chunk 12 overlaps returned chunk 11 (L142-L156 vs L148-L176) to verify covered-span exclusion.
    chart_spans = [
        (1, 14),
        (15, 28),
        (29, 42),
        (43, 56),
        (57, 70),
        (71, 84),
        (85, 98),
        (99, 112),
        (113, 126),
        (127, 140),
        (141, 147),
        (142, 156),  # chunk 11: returned when max_results=12
        (148, 176),  # chunk 12: overlaps L148-L156; uncovered tail starts at L157
        (170, 195),  # chunk 13
        (190, 212),  # chunk 14
    ]
    assert len(chart_spans) == 15

    chunks = _build_synthetic_chunks(
        repository_id="acme/stocks",
        repository_name="stocks",
        file_path="backend/app/services/chart_data.py",
        spans=chart_spans,
        id_prefix="chart",
        content_prefix="chart_step",
    )

    chroma = ChromaService(
        collection_name="test_q6a_chart_data",
        upsert_batch_size=32,
        client=chromadb.EphemeralClient(),
    )
    emb = LocalEmbeddingService(batch_size=16)
    _upsert_synthetic_chunks(chroma, emb, chunks)

    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index("acme/stocks", "stocks", chunks)

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=12,
    )

    # Existing retrieve_chunks_for_files() callers still receive list[HybridSearchResult]
    raw_list = hybrid.retrieve_chunks_for_files(
        "acme/stocks",
        ["backend/app/services/chart_data.py"],
        repository_id="acme/stocks",
        max_results=12,
    )
    assert isinstance(raw_list, list)
    assert len(raw_list) == 12
    assert all(isinstance(item, HybridSearchResult) for item in raw_list)

    # retrieve_by_files_payload() exposes omitted_by_file and excludes already-covered lines
    capped_payload = hybrid.retrieve_by_files_payload(
        "acme/stocks",
        ["backend/app/services/chart_data.py"],
        repository_id="acme/stocks",
        max_results=12,
    )
    assert len(capped_payload["documents"][0]) == 12
    assert capped_payload["omitted_by_file"] == {
        "backend/app/services/chart_data.py": {
            "file_path": "backend/app/services/chart_data.py",
            "total_chunks": 15,
            "returned_chunks": 12,
            "omitted_chunks": 3,
            "omitted_line_ranges": ((157, 212),),
            "unranged_omitted_count": 0,
        }
    }

    # With effective single-file ceiling >= 30, RAGService.ask() retrieves all 15 chunks
    rag = RAGService(search_service=hybrid, profile_service=MagicMock())
    rag.profile_service.load_profile.return_value = None
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"
    rag.llm_service.generate_answer.return_value = "Grounded chart_data answer."

    res = rag.ask("acme/stocks", "Explain backend/app/services/chart_data.py")
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "chart_chunk_14_L190_212" in sent_prompt
    assert "chart_chunk_0_L1_14" in sent_prompt
    assert res["sources"] == [
        {"file_path": "backend/app/services/chart_data.py", "language": "python"}
    ]

    full_payload = hybrid.retrieve_by_files_payload(
        "acme/stocks",
        ["backend/app/services/chart_data.py"],
        repository_id="acme/stocks",
        max_results=settings.RAG_TARGETED_MAX_CHUNKS,
    )
    assert len(full_payload["documents"][0]) == 15
    assert full_payload["omitted_by_file"] == {}


def test_single_file_exceeding_ceiling_reports_accurate_and_unranged_omissions(
    tmp_path,
    monkeypatch,
):
    # 36-chunk file exceeds default RAG_TARGETED_MAX_CHUNKS=30 and custom configured ceiling=8
    spans = [(i * 10 + 1, i * 10 + 10) for i in range(36)]
    chunks = _build_synthetic_chunks(
        repository_id="acme/big",
        repository_name="big",
        file_path="backend/app/services/large_report.py",
        spans=spans,
        id_prefix="big",
        content_prefix="report_fn",
    )

    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index("acme/big", "big", chunks)

    hybrid = HybridSearchService(
        semantic_search=MagicMock(chroma=None),
        bm25_service=bm25,
        hybrid_top_k=12,
    )

    observed_max_results: list[int | None] = []
    orig_payload_fn = hybrid.retrieve_by_files_payload

    def _spy_payload(repo_name, file_paths, *, repository_id=None, max_results=None):
        observed_max_results.append(max_results)
        return orig_payload_fn(
            repo_name,
            file_paths,
            repository_id=repository_id,
            max_results=max_results,
        )

    monkeypatch.setattr(hybrid, "retrieve_by_files_payload", _spy_payload)

    rag = RAGService(search_service=hybrid, profile_service=MagicMock())
    rag.profile_service.load_profile.return_value = None
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"
    rag.llm_service.generate_answer.return_value = "Large report answer."

    # Default ceiling (30): retrieves first 30 chunks (L1-L300) and pack_context still bounds output
    rag.ask("acme/big", "Explain backend/app/services/large_report.py")
    assert observed_max_results == [30]
    default_payload = orig_payload_fn(
        "acme/big",
        ["backend/app/services/large_report.py"],
        max_results=observed_max_results[0],
    )
    assert len(default_payload["documents"][0]) == 30
    assert default_payload["omitted_by_file"]["backend/app/services/large_report.py"] == {
        "file_path": "backend/app/services/large_report.py",
        "total_chunks": 36,
        "returned_chunks": 30,
        "omitted_chunks": 6,
        "omitted_line_ranges": ((301, 360),),
        "unranged_omitted_count": 0,
    }

    # Configurable ceiling: monkeypatching RAG_TARGETED_MAX_CHUNKS=8 caps retrieval to 8 chunks
    observed_max_results.clear()
    monkeypatch.setattr(settings, "RAG_TARGETED_MAX_CHUNKS", 8)
    rag.ask("acme/big", "Explain backend/app/services/large_report.py")
    assert observed_max_results == [8]
    custom_payload = orig_payload_fn(
        "acme/big",
        ["backend/app/services/large_report.py"],
        max_results=observed_max_results[0],
    )
    assert len(custom_payload["documents"][0]) == 8
    assert custom_payload["omitted_by_file"]["backend/app/services/large_report.py"] == {
        "file_path": "backend/app/services/large_report.py",
        "total_chunks": 36,
        "returned_chunks": 8,
        "omitted_chunks": 28,
        "omitted_line_ranges": ((81, 360),),
        "unranged_omitted_count": 0,
    }

    # Unranged omitted chunks and non-contiguous gaps are handled without bridging or LNone
    fake_chroma = SimpleNamespace(
        get_by_file_paths=lambda *args, **kwargs: {
            "ids": ["u0", "u1", "u2", "u3"],
            "documents": ["a", "b", "c", "d"],
            "metadatas": [
                {"file_path": "mod.py", "repository_id": "r/1", "start_line": 1, "end_line": 10},
                {"file_path": "mod.py", "repository_id": "r/1", "start_line": 15, "end_line": 25},
                {"file_path": "mod.py", "repository_id": "r/1", "start_line": 40, "end_line": 60},
                {"file_path": "mod.py", "repository_id": "r/1", "start_line": 90, "chunk_index": 3},
            ],
        }
    )
    edge_hybrid = HybridSearchService(
        semantic_search=SimpleNamespace(chroma=fake_chroma),
        bm25_service=SimpleNamespace(
            has_index=lambda *a, **kw: False,
            get_chunks_by_file_paths=lambda *a, **kw: [],
        ),
        hybrid_top_k=2,
    )
    # u3 has start_line=90 and no end_line, so sorted order is u0, u1, u2, u3.
    # With max_results=1: u0 returned; u1 (L15-25), u2 (L40-60), u3 (unranged) omitted.
    edge_payload = edge_hybrid.retrieve_by_files_payload("r/1", ["mod.py"], max_results=1)
    assert edge_payload["omitted_by_file"]["mod.py"] == {
        "file_path": "mod.py",
        "total_chunks": 4,
        "returned_chunks": 1,
        "omitted_chunks": 3,
        "omitted_line_ranges": ((15, 25), (40, 60)),
        "unranged_omitted_count": 1,
    }


def test_merge_payloads_preserves_and_merges_omitted_by_file_without_covered_or_duplicate_ranges():
    # 1. Preserves primary omitted_by_file and subtracts lines covered by secondary hybrid hits
    primary = {
        "ids": [["c1", "c2"]],
        "documents": [["part1", "part2"]],
        "metadatas": [
            [
                {
                    "file_path": "backend/app/services/chart_data.py",
                    "start_line": 1,
                    "end_line": 80,
                },
                {
                    "file_path": "backend/app/services/chart_data.py",
                    "start_line": 81,
                    "end_line": 156,
                },
            ]
        ],
        "distances": [[0.0, 0.0]],
        "omitted_by_file": {
            "backend/app/services/chart_data.py": {
                "file_path": "backend/app/services/chart_data.py",
                "total_chunks": 4,
                "returned_chunks": 2,
                "omitted_chunks": 2,
                "omitted_line_ranges": ((157, 212),),
                "unranged_omitted_count": 0,
            }
        },
    }
    secondary = {
        "ids": [["c3", "other_1"]],
        "documents": [["tail slice", "other file"]],
        "metadatas": [
            [
                {
                    "file_path": "backend/app/services/chart_data.py",
                    "start_line": 157,
                    "end_line": 180,
                },
                {"file_path": "backend/app/core/config.py", "start_line": 1, "end_line": 20},
            ]
        ],
        "distances": [[0.1, 0.2]],
    }
    merged = _merge_payloads(primary, secondary, max_results=10)
    assert merged["ids"] == [["c1", "c2", "c3", "other_1"]]
    assert merged["omitted_by_file"] == {
        "backend/app/services/chart_data.py": {
            "file_path": "backend/app/services/chart_data.py",
            "total_chunks": 4,
            "returned_chunks": 3,
            "omitted_chunks": 1,
            "omitted_line_ranges": ((181, 212),),
            "unranged_omitted_count": 0,
        }
    }

    # 2. Truncating primary itself records dropped targeted spans deterministically
    primary_many = {
        "ids": [["a1", "a2", "a3", "a4"]],
        "documents": [["d1", "d2", "d3", "d4"]],
        "metadatas": [
            [
                {"file_path": "src/a.py", "start_line": 1, "end_line": 10},
                {"file_path": "src/a.py", "start_line": 11, "end_line": 20},
                {"file_path": "src/a.py", "start_line": 18, "end_line": 30},
                {"file_path": "src/a.py", "start_line": 31, "end_line": 40},
            ]
        ],
        "distances": [[0.0, 0.0, 0.0, 0.0]],
        "omitted_by_file": {
            "src/a.py": {
                "file_path": "src/a.py",
                "total_chunks": 5,
                "returned_chunks": 4,
                "omitted_chunks": 1,
                "omitted_line_ranges": ((41, 55),),
                "unranged_omitted_count": 0,
            }
        },
    }
    truncated_merge = _merge_payloads(
        primary_many,
        {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        max_results=2,
    )
    assert truncated_merge["ids"] == [["a1", "a2"]]
    assert truncated_merge["omitted_by_file"] == {
        "src/a.py": {
            "file_path": "src/a.py",
            "total_chunks": 5,
            "returned_chunks": 2,
            "omitted_chunks": 3,
            "omitted_line_ranges": ((21, 55),),
            "unranged_omitted_count": 0,
        }
    }

    # 3. Merges omitted_by_file from both payloads without duplicates and ignores non-dict mocks
    both_merged = _merge_payloads(
        {
            "ids": [["x1"]],
            "documents": [["dx1"]],
            "metadatas": [[{"file_path": "src/a.py", "start_line": 1, "end_line": 10}]],
            "distances": [[0.0]],
            "omitted_by_file": {
                "src/a.py": {
                    "file_path": "src/a.py",
                    "omitted_chunks": 1,
                    "omitted_line_ranges": ((15, 25),),
                    "unranged_omitted_count": 0,
                }
            },
        },
        {
            "ids": [["y1"]],
            "documents": [["dy1"]],
            "metadatas": [[{"file_path": "src/b.py", "start_line": 1, "end_line": 5}]],
            "distances": [[0.1]],
            "omitted_by_file": {
                "src/a.py": {
                    "file_path": "src/a.py",
                    "omitted_chunks": 1,
                    "omitted_line_ranges": ((15, 25), (30, 40)),
                    "unranged_omitted_count": 0,
                },
                "src/b.py": {
                    "file_path": "src/b.py",
                    "omitted_chunks": 1,
                    "omitted_line_ranges": ((6, 15),),
                    "unranged_omitted_count": 0,
                },
            },
        },
        max_results=10,
    )
    assert list(both_merged["omitted_by_file"].keys()) == ["src/a.py", "src/b.py"]
    assert both_merged["omitted_by_file"]["src/a.py"]["omitted_line_ranges"] == (
        (15, 25),
        (30, 40),
    )
    assert both_merged["omitted_by_file"]["src/b.py"]["omitted_line_ranges"] == ((6, 15),)

    mock_safe = _merge_payloads(
        {
            "ids": [["x1"]],
            "documents": [["dx1"]],
            "metadatas": [[{"file_path": "src/a.py", "start_line": 1, "end_line": 10}]],
            "distances": [[0.0]],
            "omitted_by_file": MagicMock(),
        },
        {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        max_results=5,
    )
    assert mock_safe["omitted_by_file"] == {}


def test_multi_file_omissions_preserve_repo_isolation_and_deterministic_ordering(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    alice_alpha = _build_synthetic_chunks(
        repository_id="alice/app",
        repository_name="app",
        file_path="backend/alpha.py",
        spans=[(1, 10), (11, 20), (21, 30), (31, 40), (41, 50)],
        id_prefix="alice_a",
        content_prefix="alice_alpha",
    )
    alice_beta = _build_synthetic_chunks(
        repository_id="alice/app",
        repository_name="app",
        file_path="backend/beta.py",
        spans=[(1, 10), (11, 20), (21, 30), (31, 40)],
        id_prefix="alice_b",
        content_prefix="alice_beta",
    )
    bob_alpha = _build_synthetic_chunks(
        repository_id="bob/app",
        repository_name="app",
        file_path="backend/alpha.py",
        spans=[(1, 100), (101, 200)],
        id_prefix="bob_a",
        content_prefix="bob_alpha",
    )
    bob_beta = _build_synthetic_chunks(
        repository_id="bob/app",
        repository_name="app",
        file_path="backend/beta.py",
        spans=[(1, 100), (101, 200)],
        id_prefix="bob_b",
        content_prefix="bob_beta",
    )

    chroma = ChromaService(
        collection_name="test_multi_file_isolation_omissions",
        upsert_batch_size=32,
        client=chromadb.EphemeralClient(),
    )
    emb = LocalEmbeddingService(batch_size=16)
    all_chunks = alice_alpha + alice_beta + bob_alpha + bob_beta
    _upsert_synthetic_chunks(chroma, emb, all_chunks)

    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index("alice/app", "app", alice_alpha + alice_beta)
    bm25.build_index("bob/app", "app", bob_alpha + bob_beta)

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=4,
    )

    # Order passed is beta.py first, alpha.py second; output ordering must deterministically match
    payload = hybrid.retrieve_by_files_payload(
        "alice/app",
        ["backend/beta.py", "backend/alpha.py"],
        repository_id="alice/app",
        max_results=4,
    )
    assert [m["repository_id"] for m in payload["metadatas"][0]] == ["alice/app"] * 4
    assert [m["file_path"] for m in payload["metadatas"][0]] == [
        "backend/beta.py",
        "backend/beta.py",
        "backend/alpha.py",
        "backend/alpha.py",
    ]
    assert list(payload["omitted_by_file"].keys()) == [
        "backend/beta.py",
        "backend/alpha.py",
    ]
    assert payload["omitted_by_file"]["backend/beta.py"] == {
        "file_path": "backend/beta.py",
        "total_chunks": 4,
        "returned_chunks": 2,
        "omitted_chunks": 2,
        "omitted_line_ranges": ((21, 40),),
        "unranged_omitted_count": 0,
    }
    assert payload["omitted_by_file"]["backend/alpha.py"] == {
        "file_path": "backend/alpha.py",
        "total_chunks": 5,
        "returned_chunks": 2,
        "omitted_chunks": 3,
        "omitted_line_ranges": ((21, 50),),
        "unranged_omitted_count": 0,
    }

    # bob/app remains completely isolated
    bob_payload = hybrid.retrieve_by_files_payload(
        "bob/app",
        ["backend/alpha.py"],
        repository_id="bob/app",
        max_results=4,
    )
    assert len(bob_payload["documents"][0]) == 2
    assert all(m["repository_id"] == "bob/app" for m in bob_payload["metadatas"][0])
    assert bob_payload["omitted_by_file"] == {}

    # Multi-file RAGService.ask() keeps HYBRID_TOP_K rather than single-file cap
    observed_caps: list[int | None] = []
    orig_fn = hybrid.retrieve_by_files_payload

    def _spy(repo, files, *, repository_id=None, max_results=None):
        observed_caps.append(max_results)
        return orig_fn(repo, files, repository_id=repository_id, max_results=max_results)

    monkeypatch.setattr(hybrid, "retrieve_by_files_payload", _spy)
    rag = RAGService(search_service=hybrid, profile_service=MagicMock())
    rag.profile_service.load_profile.return_value = None
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"
    rag.llm_service.generate_answer.return_value = "Multi-file answer."

    rag.ask("alice/app", "Compare backend/alpha.py and backend/beta.py")
    assert observed_caps == [settings.HYBRID_TOP_K]


def test_single_file_analysis_intent_retains_more_than_20_targeted_chunks_across_merge(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    # 1. Direct _merge_payloads check: 26 targeted chunks + 20 hybrid chunks under
    #    max_results=20 and primary_max_results=30 retain all 26 targeted chunks + bounded hybrid
    primary_26 = {
        "ids": [[f"t_{i}" for i in range(26)]],
        "documents": [[f"def targeted_fn_{i}(): return {i}" for i in range(26)]],
        "metadatas": [
            [
                {
                    "file_path": "backend/app/services/arch_service.py",
                    "start_line": i * 10 + 1,
                    "end_line": i * 10 + 10,
                }
                for i in range(26)
            ]
        ],
        "distances": [[0.0] * 26],
        "omitted_by_file": {},
    }
    secondary_20 = {
        "ids": [[f"h_{i}" for i in range(20)]],
        "documents": [[f"def hybrid_fn_{i}(): return {i}" for i in range(20)]],
        "metadatas": [
            [
                {
                    "file_path": f"backend/app/other/mod_{i}.py",
                    "start_line": 1,
                    "end_line": 5,
                }
                for i in range(20)
            ]
        ],
        "distances": [[0.1] * 20],
    }
    merged_26 = _merge_payloads(
        primary_26,
        secondary_20,
        max_results=20,
        primary_max_results=30,
    )
    assert merged_26["ids"][0][:26] == [f"t_{i}" for i in range(26)]
    assert len(merged_26["ids"][0]) == 36  # 26 targeted + 10 bounded secondary
    assert merged_26["omitted_by_file"] == {}

    # Bounded primary cap (30) when primary exceeds primary_max_results (35 > 30)
    primary_35 = {
        "ids": [[f"t_{i}" for i in range(35)]],
        "documents": [[f"def targeted_fn_{i}(): return {i}" for i in range(35)]],
        "metadatas": [
            [
                {
                    "file_path": "backend/app/services/arch_service.py",
                    "start_line": i * 10 + 1,
                    "end_line": i * 10 + 10,
                }
                for i in range(35)
            ]
        ],
        "distances": [[0.0] * 35],
        "omitted_by_file": {},
    }
    merged_35 = _merge_payloads(
        primary_35,
        secondary_20,
        max_results=20,
        primary_max_results=30,
    )
    assert merged_35["ids"][0][:30] == [f"t_{i}" for i in range(30)]
    assert len(merged_35["ids"][0]) == 40  # 30 primary + 10 bounded secondary
    assert merged_35["omitted_by_file"] == {
        "backend/app/services/arch_service.py": {
            "file_path": "backend/app/services/arch_service.py",
            "total_chunks": 35,
            "returned_chunks": 30,
            "omitted_chunks": 5,
            "omitted_line_ranges": ((301, 350),),
            "unranged_omitted_count": 0,
        }
    }

    # 2. End-to-end RAGService.ask() with a single-file architecture query (>20 chunks)
    arch_chunks = _build_synthetic_chunks(
        repository_id="acme/arch",
        repository_name="arch",
        file_path="backend/app/services/arch_service.py",
        spans=[(i * 10 + 1, i * 10 + 10) for i in range(25)],
        id_prefix="arch",
        content_prefix="arch_step",
    )
    router_chunks = _build_synthetic_chunks(
        repository_id="acme/arch",
        repository_name="arch",
        file_path="backend/app/core/router.py",
        spans=[(1, 10), (11, 20)],
        id_prefix="router",
        content_prefix="architecture_route_handler",
    )
    model_chunks = _build_synthetic_chunks(
        repository_id="acme/arch",
        repository_name="arch",
        file_path="backend/app/models/order.py",
        spans=[(1, 10)],
        id_prefix="order",
        content_prefix="order_model",
    )

    all_chunks = arch_chunks + router_chunks + model_chunks
    chroma = ChromaService(
        collection_name="test_single_file_analysis_gt20",
        upsert_batch_size=32,
        client=chromadb.EphemeralClient(),
    )
    emb = LocalEmbeddingService(batch_size=16)
    _upsert_synthetic_chunks(chroma, emb, all_chunks)

    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index("acme/arch", "arch", all_chunks)

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=12,
    )

    observed_targeted_caps: list[int | None] = []
    observed_search_caps: list[int | None] = []
    orig_targeted = hybrid.retrieve_by_files_payload
    orig_search = hybrid.search

    def _spy_targeted(repo, files, *, repository_id=None, max_results=None):
        observed_targeted_caps.append(max_results)
        return orig_targeted(repo, files, repository_id=repository_id, max_results=max_results)

    def _spy_search(*args, **kwargs):
        observed_search_caps.append(kwargs.get("n_results"))
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(hybrid, "retrieve_by_files_payload", _spy_targeted)
    monkeypatch.setattr(hybrid, "search", _spy_search)

    rag = RAGService(search_service=hybrid, profile_service=MagicMock())
    rag.profile_service.load_profile.return_value = None
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"
    rag.llm_service.generate_answer.return_value = "Architecture answer."

    arch_q = "Explain the architecture of backend/app/services/arch_service.py"
    assert QuestionClassifier().classify(arch_q) == "architecture"
    res = rag.ask("acme/arch", arch_q)

    assert observed_targeted_caps == [30]
    assert observed_search_caps == [20]

    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "arch_chunk_0_L1_10" in sent_prompt
    assert "arch_chunk_20_L201_210" in sent_prompt
    assert "arch_chunk_24_L241_250" in sent_prompt
    source_paths = {s["file_path"] for s in res["sources"]}
    assert "backend/app/services/arch_service.py" in source_paths
    assert "backend/app/core/router.py" in source_paths

    # Multi-file analysis query preserves max_results=20 for retrieve_by_files_payload
    observed_targeted_caps.clear()
    observed_search_caps.clear()
    rag.ask(
        "acme/arch",
        "Explain the architecture of backend/app/services/arch_service.py "
        "and backend/app/core/router.py",
    )
    assert observed_targeted_caps == [20]
    assert observed_search_caps == [20]


def test_file_detector_nextjs_route_groups_dynamic_segments_and_non_optional_manifest():
    detector = FileDetector()
    manifest = [
        "app/(workspace)/dashboard/page.tsx",
        "app/(auth)/login/page.tsx",
        "src/app/(marketing)/pricing/page.tsx",
        "app/(workspace)/projects/[projectId]/page.tsx",
        "app/(admin)/dashboard/page.tsx",
        "app/settings/page.tsx",
    ]

    # 1. Raw extraction preserves route groups, dynamic brackets, wrappers & Windows slashes
    assert (
        detector.detect("Explain app/(workspace)/dashboard/page.tsx")
        == "app/(workspace)/dashboard/page.tsx"
    )
    assert (
        detector.detect("Check (app/(auth)/login/page.tsx).")
        == "app/(auth)/login/page.tsx"
    )
    assert (
        detector.detect("Inspect `src/app/(marketing)/pricing/page.tsx`!")
        == "src/app/(marketing)/pricing/page.tsx"
    )
    assert (
        detector.detect(r"Explain app\(workspace)\projects\[projectId]\page.tsx")
        == "app/(workspace)/projects/[projectId]/page.tsx"
    )
    assert (
        detector.detect("Compare (auth)/login/page.tsx and [app/(workspace)/dashboard/page.tsx]")
        == "(auth)/login/page.tsx"
    )
    assert detector.detect_all(
        "Compare (auth)/login/page.tsx and [app/(workspace)/dashboard/page.tsx]"
    ) == ["(auth)/login/page.tsx", "app/(workspace)/dashboard/page.tsx"]

    # 2. Exact route-group paths disambiguate matching basenames/suffixes cleanly
    ws_dash = detector.analyze(
        "Explain app/(workspace)/dashboard/page.tsx",
        indexed_files=manifest,
    )
    assert ws_dash.is_file_specific is True
    assert ws_dash.resolved_files == ("app/(workspace)/dashboard/page.tsx",)
    assert ws_dash.ambiguous_matches == {}
    assert ws_dash.unresolved_files == ()

    # Suffix without route group reports ambiguity across both groups instead of guessing
    ambig_dash = detector.analyze("Explain dashboard/page.tsx", indexed_files=manifest)
    assert ambig_dash.resolved_files == ()
    assert ambig_dash.ambiguous_matches == {
        "dashboard/page.tsx": (
            "app/(admin)/dashboard/page.tsx",
            "app/(workspace)/dashboard/page.tsx",
        )
    }

    # 3. Route groups + dynamic route segments resolve cleanly
    dyn = detector.analyze(
        "How does app/(workspace)/projects/[projectId]/page.tsx load project data?",
        indexed_files=manifest,
    )
    assert dyn.resolved_files == ("app/(workspace)/projects/[projectId]/page.tsx",)

    # 4. Route groups are NEVER treated as optional path segments in either direction
    omitted_group = detector.analyze(
        "Explain app/dashboard/page.tsx",
        indexed_files=manifest,
    )
    assert omitted_group.resolved_files == ()
    assert omitted_group.unresolved_files == ("app/dashboard/page.tsx",)

    fabricated_group = detector.analyze(
        "Explain app/(workspace)/settings/page.tsx",
        indexed_files=manifest,
    )
    assert fabricated_group.resolved_files == ()
    assert fabricated_group.unresolved_files == ("app/(workspace)/settings/page.tsx",)

    # 5. Prose mentioning route-group concepts or method calls does not trigger false files
    prose = detector.analyze(
        "How do route groups such as (workspace) and (auth) work with self.go()?",
        indexed_files=manifest,
    )
    assert prose.is_file_specific is False
    assert prose.raw_candidates == ()
    assert prose.resolved_files == ()


def _setup_stage2c4_route_group_rag(
    tmp_path,
    monkeypatch,
    *,
    collection_name: str,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    repo_a = tmp_path / "repo_alice"
    repo_b = tmp_path / "repo_bob"

    _write(
        repo_a / "app/(workspace)/dashboard/page.tsx",
        "export default function AliceWorkspaceDashboard() {\n"
        "  return 'ALICE_WORKSPACE_DASHBOARD_ONLY';\n"
        "}\n",
    )
    _write(
        repo_a / "app/(auth)/login/page.tsx",
        "export default function AliceAuthLogin() {\n"
        "  return 'ALICE_AUTH_LOGIN_ONLY';\n"
        "}\n",
    )
    _write(
        repo_a / "src/app/(marketing)/pricing/page.tsx",
        "export default function AlicePricingPage() {\n"
        "  return 'ALICE_MARKETING_PRICING_ONLY';\n"
        "}\n",
    )
    _write(
        repo_a / "app/(workspace)/projects/[projectId]/page.tsx",
        "export default function AliceProjectDetail({ params }: any) {\n"
        "  return params.projectId + '_ALICE_PROJECT_DETAIL';\n"
        "}\n",
    )
    _write(
        repo_a / "app/(workspace)/layout.tsx",
        "export default function WorkspaceLayout({ children }: any) { return children; }\n",
    )
    _write(
        repo_a / "app/layout.tsx",
        "export default function RootLayout({ children }: any) { return children; }\n",
    )
    _write(
        repo_a / "lib/auth_overview.ts",
        "export function authenticateUser() {\n"
        "  return 'OAuth session authentication handler';\n"
        "}\n",
    )
    # Repository B contains the exact same route-group path with different code
    _write(
        repo_b / "app/(workspace)/dashboard/page.tsx",
        "export default function BobWorkspaceDashboard() {\n"
        "  return 'BOB_ISOLATED_DASHBOARD_SECRET';\n"
        "}\n",
    )

    chroma = ChromaService(
        collection_name=collection_name,
        upsert_batch_size=32,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    emb = LocalEmbeddingService(batch_size=8)

    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=240, min_chars=30, overlap_chars=20),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_a), repository_id="alice/web")
    indexer.index_repository(str(repo_b), repository_id="bob/web")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=12,
    )

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"
    rag.llm_service.generate_answer.return_value = "Grounded route-group answer."

    observed_targeted: list[tuple[str, tuple[str, ...], int | None]] = []
    observed_hybrid: list[str] = []
    orig_targeted = hybrid.retrieve_by_files_payload
    orig_search = hybrid.search

    def _spy_targeted(repo_name, files, *, repository_id=None, max_results=None):
        observed_targeted.append((repo_name, tuple(files), max_results))
        return orig_targeted(
            repo_name,
            files,
            repository_id=repository_id,
            max_results=max_results,
        )

    def _spy_search(*args, **kwargs):
        q = kwargs.get("query") if "query" in kwargs else args[1]
        observed_hybrid.append(q)
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(hybrid, "retrieve_by_files_payload", _spy_targeted)
    monkeypatch.setattr(hybrid, "search", _spy_search)
    return rag, hybrid, observed_targeted, observed_hybrid


def test_rag_stage2c4_route_groups_ambiguous_analysis_intents_and_isolation(
    tmp_path,
    monkeypatch,
):
    rag, _hybrid, observed_targeted, observed_hybrid = _setup_stage2c4_route_group_rag(
        tmp_path,
        monkeypatch,
        collection_name="test_stage2c4_route_groups",
    )

    # 1. Explicit file-analysis intents on route-group + dynamic paths use targeted retrieval
    for q, expected_path, expected_marker in (
        (
            "Explain the architecture of app/(workspace)/dashboard/page.tsx",
            "app/(workspace)/dashboard/page.tsx",
            "ALICE_WORKSPACE_DASHBOARD_ONLY",
        ),
        (
            "What improvements can be made to app/(auth)/login/page.tsx?",
            "app/(auth)/login/page.tsx",
            "ALICE_AUTH_LOGIN_ONLY",
        ),
        (
            "What are the limitations of src/app/(marketing)/pricing/page.tsx?",
            "src/app/(marketing)/pricing/page.tsx",
            "ALICE_MARKETING_PRICING_ONLY",
        ),
        (
            "What parameters are used in app/(workspace)/projects/[projectId]/page.tsx?",
            "app/(workspace)/projects/[projectId]/page.tsx",
            "_ALICE_PROJECT_DETAIL",
        ),
    ):
        observed_targeted.clear()
        res = rag.ask("alice/web", q)
        assert observed_targeted == [("alice/web", (expected_path,), 30)]
        prompt = rag.llm_service.generate_answer.call_args.args[0]
        assert expected_marker in prompt
        assert "BOB_ISOLATED_DASHBOARD_SECRET" not in prompt
        assert any(src["file_path"] == expected_path for src in res["sources"])

    # 2. Pure-ambiguous file-analysis queries (architecture/improvements/parameters/technology)
    #    must NOT fall through to generic hybrid retrieval.
    for ambig_q in (
        "Explain the architecture connecting page.tsx and layout.tsx",
        "What improvements can be made to page.tsx?",
        "What parameters are used in page.tsx?",
        "What technologies are used in page.tsx?",
    ):
        observed_targeted.clear()
        observed_hybrid.clear()
        rag.llm_service.generate_answer.reset_mock()
        ambig_res = rag.ask("alice/web", ambig_q)
        assert ambig_res["context_used"] == 0
        assert ambig_res["sources"] == []
        assert "Multiple files match that filename" in ambig_res["answer"]
        assert "app/(workspace)/dashboard/page.tsx" in ambig_res["answer"]
        assert "app/(auth)/login/page.tsx" in ambig_res["answer"]
        assert observed_targeted == []
        assert observed_hybrid == []
        rag.llm_service.generate_answer.assert_not_called()

    # 2b. Mixed resolved + ambiguous analysis query preserves targeted retrieval + ambiguous note
    observed_targeted.clear()
    rag.llm_service.generate_answer.reset_mock()
    mixed_ambig_res = rag.ask(
        "alice/web",
        "Explain the architecture connecting app/(auth)/login/page.tsx and layout.tsx",
    )
    assert observed_targeted == [("alice/web", ("app/(auth)/login/page.tsx",), 30)]
    assert mixed_ambig_res["context_used"] >= 1
    mixed_ambig_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "ALICE_AUTH_LOGIN_ONLY" in mixed_ambig_prompt
    assert "Ambiguous filename match(es) in repository: layout.tsx" in mixed_ambig_prompt

    # 3. Missing-only file-analysis query reports missing file honestly without hybrid fallback
    observed_targeted.clear()
    observed_hybrid.clear()
    rag.llm_service.generate_answer.reset_mock()
    missing_arch = rag.ask(
        "alice/web",
        "Explain the architecture of app/(workspace)/nonexistent/page.tsx",
    )
    assert missing_arch["context_used"] == 0
    assert missing_arch["sources"] == []
    assert "not list" in missing_arch["answer"].lower()
    assert (
        "absence cannot be established" in missing_arch["answer"].lower()
        or "freshness against the current repository has not been checked"
        in missing_arch["answer"].lower()
    )
    assert "app/(workspace)/nonexistent/page.tsx" in missing_arch["answer"]
    assert observed_targeted == []
    assert observed_hybrid == []
    rag.llm_service.generate_answer.assert_not_called()

    # 4. Mixed resolved + missing references keep targeted retrieval + RETRIEVAL NOTES
    observed_targeted.clear()
    rag.llm_service.generate_answer.reset_mock()
    mixed_res = rag.ask(
        "alice/web",
        "Explain the architecture of app/(workspace)/dashboard/page.tsx "
        "and app/(workspace)/missing_panel/page.tsx",
    )
    assert observed_targeted == [("alice/web", ("app/(workspace)/dashboard/page.tsx",), 30)]
    assert mixed_res["context_used"] >= 1
    mixed_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "ALICE_WORKSPACE_DASHBOARD_ONLY" in mixed_prompt
    assert "Requested file(s) not found in indexed repository manifest" in mixed_prompt
    assert "app/(workspace)/missing_panel/page.tsx" in mixed_prompt

    # 5. Ordinary natural-language question continues using normal hybrid retrieval
    observed_targeted.clear()
    observed_hybrid.clear()
    nl_res = rag.ask("alice/web", "Where is authentication implemented?")
    assert nl_res["context_used"] >= 1
    assert observed_targeted == []
    assert observed_hybrid == ["Where is authentication implemented?"]

    # 6. Repository isolation: bob/web only ever sees Bob's content
    observed_targeted.clear()
    rag.llm_service.generate_answer.reset_mock()
    bob_res = rag.ask("bob/web", "Explain app/(workspace)/dashboard/page.tsx")
    bob_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "BOB_ISOLATED_DASHBOARD_SECRET" in bob_prompt
    assert "ALICE_WORKSPACE_DASHBOARD_ONLY" not in bob_prompt
    assert bob_res["sources"] == [
        {"file_path": "app/(workspace)/dashboard/page.tsx", "language": "typescript"}
    ]

    # 7. Priority preservation under tight budget for resolved route-group file in analysis query
    observed_targeted.clear()
    rag.llm_service.num_ctx = 1600
    tight_res = rag.ask(
        "alice/web",
        "Explain the architecture of app/(workspace)/dashboard/page.tsx",
    )
    assert tight_res["context_used"] >= 1
    assert any(
        src["file_path"] == "app/(workspace)/dashboard/page.tsx"
        for src in tight_res["sources"]
    )


def test_rag_stage2c4_combined_ambiguous_and_missing_analysis_intent_retrieval_notes(
    tmp_path,
    monkeypatch,
):
    rag, hybrid, observed_targeted, observed_hybrid = _setup_stage2c4_route_group_rag(
        tmp_path,
        monkeypatch,
        collection_name="test_stage2c4_combined_ambig_missing",
    )

    query = (
        "Explain the architecture connecting page.tsx and "
        "app/(workspace)/nonexistent/page.tsx"
    )
    assert QuestionClassifier().classify(query) in RAGService.ANALYSIS_INTENTS

    report, _indexed_files, _profile_files, _profile = rag._resolve_file_detection(
        "alice/web",
        query,
    )
    assert report.is_file_specific is True
    assert report.resolved_files == ()
    assert "page.tsx" in report.ambiguous_matches
    assert report.ambiguous_matches["page.tsx"] == (
        "app/(auth)/login/page.tsx",
        "app/(workspace)/dashboard/page.tsx",
        "app/(workspace)/projects/[projectId]/page.tsx",
        "src/app/(marketing)/pricing/page.tsx",
    )
    assert report.unresolved_files == ("app/(workspace)/nonexistent/page.tsx",)

    res = rag.ask("alice/web", query)

    assert observed_targeted == []
    assert observed_hybrid == [query]
    rag.llm_service.generate_answer.assert_called_once()

    prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" in prompt
    assert (
        "[NOTE: Requested file(s) not found in indexed repository manifest: "
        "app/(workspace)/nonexistent/page.tsx]"
    ) in prompt
    assert "[NOTE: Ambiguous filename match(es) in repository: page.tsx ->" in prompt
    assert "app/(workspace)/dashboard/page.tsx" in prompt
    assert "app/(auth)/login/page.tsx" in prompt

    assert "BOB_ISOLATED_DASHBOARD_SECRET" not in prompt
    assert "BOB_ISOLATED_DASHBOARD_SECRET" not in res["answer"]
    alice_files = set(hybrid.list_indexed_files("alice/web"))
    assert res["context_used"] >= 1
    assert len(res["sources"]) >= 1
    assert all(src["file_path"] in alice_files for src in res["sources"])

    validated = ChatResponse.model_validate(res)
    assert {
        "answer",
        "context_used",
        "sources",
        "citation_status",
        "citation_summary",
        "source_details",
    }.issubset(res.keys())
    assert res["citation_status"] == "NO_CITATIONS"
    assert res["citation_summary"] == {"total": 0, "valid": 0, "invalid": 0}
    assert isinstance(res["source_details"], list)
    assert len(res["source_details"]) == len(res["sources"])
    assert validated.answer == res["answer"]
    assert validated.context_used == res["context_used"]
    assert len(validated.sources) == len(res["sources"])
