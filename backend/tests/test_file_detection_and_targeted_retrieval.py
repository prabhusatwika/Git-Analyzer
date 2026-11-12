from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest

from app.core.config import settings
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
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25IndexService
from app.services.search.hybrid_search_service import HybridSearchService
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
    assert "could not be found" in missing_res["answer"].lower()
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
    assert "could not be found" in missing_res["answer"].lower()
    assert "nonexistent_repository.py" in missing_res["answer"]
    rag.llm_service.generate_answer.assert_not_called()

    # 5. Exact symbol query continues working without false file ambiguity
    sym_res = rag.ask("acme/nl15", "Show me filter_repository_files")
    assert sym_res["context_used"] >= 1
    assert any(
        src["file_path"] == "backend/app/services/parser/file_parser.py"
        for src in sym_res["sources"]
    )
