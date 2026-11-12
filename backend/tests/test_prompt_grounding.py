from types import SimpleNamespace
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.schemas.chat import ChatResponse
from app.schemas.repo_profile import (
    DependencyEntry,
    DetectedTechnology,
    DirectoryNode,
    EntryPointInfo,
    EvidenceItem,
    FileStatistics,
    LanguageSummary,
    ReadmeSummary,
    RepositoryProfile,
)
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.llm import llm_service
from app.services.llm.llm_service import LLMService
from app.services.rag.context_packer import (
    PackedContextUnit,
    build_citation_handle,
    format_context_unit,
)
from app.services.rag.prompt_service import (
    PromptService,
    format_repository_profile_summary,
)
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25IndexService
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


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
            vec[len(text) % 32] = 1.0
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


def _sample_profile() -> RepositoryProfile:
    return RepositoryProfile(
        repository_id="acme/web-api",
        repository_name="web-api",
        languages=[
            LanguageSummary(
                name="python",
                file_count=18,
                total_size_bytes=24000,
                extensions=[".py"],
                sample_files=["backend/app/main.py"],
            ),
            LanguageSummary(
                name="typescript",
                file_count=10,
                total_size_bytes=12000,
                extensions=[".ts", ".tsx"],
                sample_files=["frontend/src/app/page.tsx"],
            ),
        ],
        frameworks=[
            DetectedTechnology(
                name="FastAPI",
                category="backend_framework",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'fastapi'",
                    )
                ],
            ),
            DetectedTechnology(
                name="Next.js",
                category="fullstack_framework",
                evidence=[
                    EvidenceItem(source="package.json", detail="npm dependency 'next'")
                ],
            ),
        ],
        technologies=[
            DetectedTechnology(
                name="Ollama",
                category="llm_runtime",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'ollama'",
                    )
                ],
            )
        ],
        databases=[
            DetectedTechnology(
                name="PostgreSQL",
                category="database",
                evidence=[
                    EvidenceItem(
                        source="docker-compose.yml",
                        detail="Service image postgres",
                    )
                ],
            )
        ],
        dependencies=[
            DependencyEntry(
                name=f"dep-{i}",
                version="1.0.0",
                ecosystem="python",
                package_manager="pip",
                scope="runtime",
                source="backend/requirements.txt",
            )
            for i in range(40)
        ],
        package_managers=["npm", "pip"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=28,
            directory_count=2,
            important_files=["backend/app/main.py", "package.json"],
            files=["README.md", "package.json", "unique_secret_tree_marker.txt"],
            subdirectories=[],
        ),
        file_statistics=FileStatistics(
            total_files=28,
            total_size_bytes=36000,
            skipped_files=0,
        ),
        entry_points=[
            EntryPointInfo(
                path="backend/app/main.py",
                kind="api_or_app",
                reason="FastAPI app instance",
                symbol="app",
            )
        ],
        configuration_files=["package.json", "backend/requirements.txt"],
        infrastructure_files=["docker-compose.yml"],
        database_files=[],
        documentation_files=["README.md"],
        readme=ReadmeSummary(
            path="README.md",
            title="Acme Web API",
            headings=["Overview"],
            summary="Acme Web API provides repository indexing and semantic code search.",
        ),
    )


def _search_payload(items: list[dict]) -> dict:
    return {
        "ids": [[it.get("id", f"c_{i}") for i, it in enumerate(items)]],
        "documents": [[it["doc"] for it in items]],
        "metadatas": [[it.get("meta") for it in items]],
        "distances": [[it.get("distance", 0.1) for it in items]],
        "scores": [[it.get("score", 0.9) for it in items]],
    }


def test_citation_headers_ranged_single_line_unverified_and_missing_path():
    # 1. Verified multi-line range
    ranged_unit = PackedContextUnit(
        file_path="backend/app/main.py",
        language="python",
        repository_id="acme/demo",
        start_line=10,
        end_line=25,
        symbol_name="create_app",
        chunk_type="function",
        content="def create_app():\n    return object()",
        rank=0,
        chunk_index=0,
    )
    rendered_ranged = format_context_unit(1, ranged_unit)
    assert "Cite As: [backend/app/main.py:L10-L25]" in rendered_ranged
    assert build_citation_handle(ranged_unit) == "[backend/app/main.py:L10-L25]"

    # 2. Single-line unit
    single_unit = PackedContextUnit(
        file_path="backend/app/main.py",
        language="python",
        repository_id="acme/demo",
        start_line=10,
        end_line=10,
        symbol_name="PORT",
        chunk_type="constant",
        content="PORT = 8000",
        rank=0,
        chunk_index=0,
    )
    rendered_single = format_context_unit(1, single_unit)
    assert "Cite As: [backend/app/main.py:L10]" in rendered_single
    assert "L10-L10" not in rendered_single

    # 3a. Missing line bounds
    no_lines_unit = PackedContextUnit(
        file_path="README.md",
        language="markdown",
        repository_id="acme/demo",
        start_line=None,
        end_line=None,
        symbol_name="",
        chunk_type="markdown",
        content="# Project Title",
        rank=0,
        chunk_index=0,
    )
    rendered_no_lines = format_context_unit(1, no_lines_unit)
    assert "Cite As: [README.md]" in rendered_no_lines

    # 3b. Start line present, end line unverified (e.g. post-truncation fallback)
    unverified_end_unit = PackedContextUnit(
        file_path="backend/app/worker.py",
        language="python",
        repository_id="acme/demo",
        start_line=40,
        end_line=None,
        symbol_name="run",
        chunk_type="function",
        content="def run(): pass",
        rank=0,
        chunk_index=0,
        truncated=True,
    )
    rendered_unverified = format_context_unit(1, unverified_end_unit)
    assert "Lines: 40 (end line unverified)" in rendered_unverified
    assert "Cite As: [backend/app/worker.py]" in rendered_unverified

    # 4. Missing file path omits Cite As
    missing_path_unit = PackedContextUnit(
        file_path="",
        language="unknown",
        repository_id="acme/demo",
        start_line=1,
        end_line=5,
        symbol_name="",
        chunk_type="module",
        content="x = 1",
        rank=0,
        chunk_index=0,
    )
    rendered_missing = format_context_unit(1, missing_path_unit)
    assert "File: Unknown File" in rendered_missing
    assert "Cite As:" not in rendered_missing
    assert build_citation_handle(missing_path_unit) is None

    # 5. Existing context headers remain intact
    for expected in (
        "Context 1",
        "File: backend/app/main.py",
        "Language: python",
        "Lines: 10-25",
        "Symbol: create_app",
        "Chunk Type: function",
    ):
        assert expected in rendered_ranged


def test_firebase_bias_removed_and_ml_parameters_are_conditional():
    ps = PromptService()
    non_ml_context = (
        "Context 1\nFile: backend/app/core/config.py\n"
        "Cite As: [backend/app/core/config.py:L1-L5]\n\n"
        "HYBRID_TOP_K = 12\nRRF_K = 60"
    )

    prompts_to_check = [
        ps.SYSTEM_PROMPT,
        ps.build_repository_prompt(non_ml_context, "Summarize this repository"),
        ps.build_project_analysis_prompt(
            non_ml_context, "What technologies are used?", "technology"
        ),
        ps.build_project_analysis_prompt(
            non_ml_context, "Explain architecture", "architecture"
        ),
        ps.build_project_analysis_prompt(
            non_ml_context, "What parameters control search?", "parameters"
        ),
        ps.build_file_prompt(non_ml_context, "Explain config.py"),
        ps.build_code_prompt(non_ml_context, "How does RRF_K work?"),
    ]

    for prompt in prompts_to_check:
        low = prompt.lower()
        assert "firebase" not in low
        assert "firestore" not in low
        assert "expo" not in low

    # Parameters prompt for non-ML context must NOT inject ML hyperparameter categories
    non_ml_param_prompt = ps.build_project_analysis_prompt(
        non_ml_context,
        "What configuration parameters are used?",
        "parameters",
    )
    assert "Hyperparameters" not in non_ml_param_prompt
    assert "Machine-learning model input features" not in non_ml_param_prompt

    # Parameters prompt WITH real ML code context conditionally activates ML guidance
    ml_context = (
        "Context 1\nFile: ml/train.py\nCite As: [ml/train.py:L1-L12]\n\n"
        "from sklearn.ensemble import RandomForestRegressor\n"
        "clf = RandomForestRegressor(n_estimators=200, max_depth=8)\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)"
    )
    ml_param_prompt = ps.build_project_analysis_prompt(
        ml_context,
        "What hyperparameters and features are used by the prediction model?",
        "parameters",
    )
    assert "Hyperparameters" in ml_param_prompt
    assert "Machine-learning model input features" in ml_param_prompt
    assert "Model outputs" in ml_param_prompt


def test_adaptive_prompt_structures_and_evidence_separation():
    ps = PromptService()
    ctx = "File: backend/app/main.py\nCite As: [backend/app/main.py:L1-L15]\n\nPORT = 8000"

    # Narrow file question -> concise, direct instruction (no rigid 5-heading template)
    narrow_file = ps.build_file_prompt(
        ctx,
        "What port does backend/app/main.py use?",
    )
    assert "concise" in narrow_file.lower()
    assert "## Role in the Project" not in narrow_file

    # Broad file question -> optional, evidence-gated sections
    broad_file = ps.build_file_prompt(ctx, "Explain backend/app/main.py")
    assert "omit unsupported sections" in broad_file.lower()
    assert "## Role in the Project" not in broad_file  # no forced rigid ## headings

    # Repository & technology prompts -> optional/evidence-gated sections
    repo_prompt = ps.build_repository_prompt(ctx, "Give a repository overview")
    assert "omit empty" in repo_prompt.lower()
    assert "Do not automatically say that no information exists" not in repo_prompt

    tech_prompt = ps.build_project_analysis_prompt(
        ctx, "What technologies are used?", "technology"
    )
    assert "omit all others" in tech_prompt.lower()

    # Code & debugging prompts -> concise + verified vs inferred/proposed separation
    code_prompt = ps.build_code_prompt(ctx, "What does compute_budget() return?")
    assert "concise" in code_prompt.lower()

    debug_prompt = ps.build_debugging_prompt(ctx, "Why is main.py failing on startup?")
    assert "Verified Code Behavior" in debug_prompt
    assert "Possible Causes" in debug_prompt
    assert "Suggested Fix" in debug_prompt

    # Improvements / features / disadvantages / roadmap separate verified vs proposed/inference
    imp_prompt = ps.build_project_analysis_prompt(ctx, "Suggest improvements", "improvements")
    assert "[PROPOSED]" in imp_prompt
    assert "VERIFIED" in imp_prompt

    feat_prompt = ps.build_project_analysis_prompt(ctx, "Suggest new features", "features")
    assert "[PROPOSED]" in feat_prompt

    dis_prompt = ps.build_project_analysis_prompt(ctx, "What are disadvantages?", "disadvantages")
    assert "VERIFIED ISSUES" in dis_prompt
    assert "POTENTIAL RISKS" in dis_prompt
    assert "NOT ESTABLISHED" in dis_prompt

    road_prompt = ps.build_project_analysis_prompt(ctx, "Give a roadmap", "roadmap")
    assert "[PROPOSED]" in road_prompt


def test_retrieval_notes_and_truncation_guardrails_and_deduplication():
    ps = PromptService()
    trunc_context = (
        "File: backend/app/big.py\n"
        "Lines: 1-20\n"
        "Cite As: [backend/app/big.py:L1-L20]\n"
        "Note: Truncated to fit context budget (lines 21-80 omitted).\n\n"
        "def big(): pass"
    )
    notes = [
        "[NOTE: Requested file(s) not found in indexed repository manifest: missing_mod.py]",
        "[NOTE: Ambiguous filename match(es) in repository: page.tsx -> a/page.tsx, b/page.tsx]",
    ]

    prompt = ps.build_project_analysis_prompt(
        trunc_context,
        "Explain the architecture of missing_mod.py and page.tsx",
        "architecture",
        repository_name="acme/demo",
        retrieval_notes=notes,
    )
    assert "RETRIEVAL NOTES:" in prompt
    assert prompt.count("missing_mod.py") >= 1
    assert "never claim to have inspected unavailable files" in prompt.lower()
    assert "ask the user to clarify" in prompt.lower()
    assert "Note: Truncated" in prompt
    assert "omitted lines" in prompt.lower()

    # If a note is already inside `context` (e.g. direct pack_context preamble),
    # PromptService does NOT double-insert a duplicate copy in RETRIEVAL NOTES.
    embedded_context = notes[0] + "\n" + trunc_context
    dedup_prompt = ps.build_project_analysis_prompt(
        embedded_context,
        "Explain architecture",
        "architecture",
        retrieval_notes=[notes[0]],
    )
    assert dedup_prompt.count(notes[0]) == 1


def test_repository_profile_summary_formatting_citations_and_strict_limits():
    assert format_repository_profile_summary(None) == ""
    assert format_repository_profile_summary(_sample_profile(), max_chars=0) == ""

    profile = _sample_profile()
    summary = format_repository_profile_summary(profile, max_chars=1200)
    assert summary
    assert len(summary) <= 1200
    assert "acme/web-api" in summary
    assert "[backend/requirements.txt]" in summary
    assert "[package.json]" in summary
    assert "[docker-compose.yml]" in summary
    assert "[backend/app/main.py]" in summary
    assert "[README.md]" in summary
    # Must not dump raw directory_tree or entire dependency list
    assert "unique_secret_tree_marker.txt" not in summary
    assert "dep-39" not in summary

    # Strict cap check across tight character limits without broken citation brackets
    for limit in (40, 90, 180, 350, 600):
        bounded = format_repository_profile_summary(profile, max_chars=limit)
        assert len(bounded) <= limit
        if "[" in bounded:
            assert bounded.count("[") == bounded.count("]")

    # Missing evidence inside a technology must NOT fabricate a `[...]` citation
    sparse = SimpleNamespace(
        repository_id="acme/minimal",
        repository_name="minimal",
        languages=[],
        frameworks=[SimpleNamespace(name="CustomFramework", evidence=[])],
        technologies=[],
        databases=[],
        package_managers=[],
        entry_points=[],
        configuration_files=[],
        infrastructure_files=[],
        database_files=[],
        file_statistics=SimpleNamespace(total_files=1),
        readme=None,
    )
    sparse_summary = format_repository_profile_summary(sparse, max_chars=500)
    assert "CustomFramework" in sparse_summary
    assert "[" not in sparse_summary

    # Config setting validation for RAG_PROFILE_SUMMARY_MAX_CHARS
    assert Settings().RAG_PROFILE_SUMMARY_MAX_CHARS == 1200
    for invalid in (
        {"RAG_PROFILE_SUMMARY_MAX_CHARS": 50},
        {"RAG_PROFILE_SUMMARY_MAX_CHARS": True},
        {"RAG_PROFILE_SUMMARY_MAX_CHARS": 25000},
    ):
        with pytest.raises(ValidationError):
            Settings(**invalid)


def test_rag_profile_injection_rules_single_load_and_budget_accounting(monkeypatch):
    profile = _sample_profile()
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = profile

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "backend/app/main.py",
        "backend/app/core/config.py",
        "frontend/src/app/page.tsx",
        "frontend/src/app/login/page.tsx",
    ]
    base_payload = _search_payload(
        [
            {
                "id": "c1",
                "doc": "def create_app():\n    return 'app'",
                "meta": {
                    "repository_id": "acme/web-api",
                    "file_path": "backend/app/main.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "create_app",
                    "chunk_type": "function",
                },
            }
        ]
    )
    mock_search.search.return_value = base_payload
    mock_search.retrieve_by_files_payload.return_value = base_payload

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = "Verified [backend/app/main.py:L1-L2]."

    # 1. Repository-wide & analysis intents include profile summary and load profile ONLY ONCE
    for q in (
        "Give a project overview of this repository",
        "What technologies does this project use?",
        "Explain the system architecture",
    ):
        mock_profile_svc.load_profile.reset_mock()
        rag.llm_service.generate_answer.reset_mock()
        res = rag.ask("acme/web-api", q)
        mock_profile_svc.load_profile.assert_called_once_with("acme/web-api")
        sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
        assert "REPOSITORY PROFILE:" in sent_prompt
        assert "[backend/requirements.txt]" in sent_prompt
        assert res["context_used"] == 1
        ChatResponse.model_validate(res)  # Unchanged ChatResponse schema

    # 2. Narrow file, symbol/code, and debugging questions exclude unnecessary profile summary
    for q in (
        "Explain backend/app/main.py",
        "How does create_app work?",
        "Why is create_app crashing with runtime error?",
    ):
        mock_profile_svc.load_profile.reset_mock()
        rag.llm_service.generate_answer.reset_mock()
        res = rag.ask("acme/web-api", q)
        mock_profile_svc.load_profile.assert_called_once_with("acme/web-api")
        sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
        assert "REPOSITORY PROFILE:" not in sent_prompt
        ChatResponse.model_validate(res)

    # 3. Analysis query with missing & ambiguous files emits RETRIEVAL NOTES once
    rag.llm_service.generate_answer.reset_mock()
    rag.ask("acme/web-api", "Explain the architecture of nonexistent_file.py and page.tsx")
    analysis_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" in analysis_prompt
    assert analysis_prompt.count("Requested file(s) not found") == 1
    assert analysis_prompt.count("Ambiguous filename match(es)") == 1

    # 4. Budget calculation accounts for profile summary + retrieval notes length
    rag.llm_service.num_ctx = 4096
    budget_no_profile = rag._compute_context_budget(
        intent="repository",
        file_name=None,
        resolved_files=(),
        question="Overview",
        repository_name="acme/web-api",
        profile_summary="",
        retrieval_notes=(),
    )
    budget_with_profile = rag._compute_context_budget(
        intent="repository",
        file_name=None,
        resolved_files=(),
        question="Overview",
        repository_name="acme/web-api",
        profile_summary="X" * 1000,
        retrieval_notes=("[NOTE: missing]",),
    )
    assert budget_with_profile < budget_no_profile

    # 5. Missing profile (None) handles gracefully in ask()
    mock_profile_svc.load_profile.return_value = None
    rag.llm_service.generate_answer.reset_mock()
    no_prof_res = rag.ask("acme/web-api", "What technologies does this project use?")
    assert no_prof_res["context_used"] == 1
    assert "REPOSITORY PROFILE:" not in rag.llm_service.generate_answer.call_args.args[0]


def test_backward_compatibility_prompt_calls_and_llm_service_contract(monkeypatch):
    ps = PromptService()
    # Positional 2-arg / 3-arg calls preserved
    assert "ctx" in ps.build_repository_prompt("ctx", "q")
    assert "ctx" in ps.build_project_analysis_prompt("ctx", "q", "architecture")
    assert "ctx" in ps.build_file_prompt("ctx", "q")
    assert "ctx" in ps.build_code_prompt("ctx", "q")

    # LLMService sends unified system prompt and preserves options contract
    mock_chat = MagicMock(return_value={"message": {"content": "Answer [a.py:L1-L2]."}})
    monkeypatch.setattr(llm_service, "chat", mock_chat)
    svc = LLMService()
    assert svc.SYSTEM_PROMPT == PromptService.SYSTEM_PROMPT
    assert "never generate markdown reference-style link definitions" in svc.SYSTEM_PROMPT.lower()
    out = svc.generate_answer("User prompt")
    assert out == "Answer [a.py:L1-L2]."
    kwargs = mock_chat.call_args.kwargs
    assert kwargs["messages"][0] == {"role": "system", "content": PromptService.SYSTEM_PROMPT}
    assert kwargs["options"] == {
        "num_ctx": settings.OLLAMA_NUM_CTX,
        "temperature": settings.OLLAMA_TEMPERATURE,
        "top_p": settings.OLLAMA_TOP_P,
    }


def test_e2e_rag_pipeline_citation_handles_and_profile_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )
    repo = tmp_path / "repo"
    _write(
        repo / "requirements.txt",
        "fastapi==0.115.0\nuvicorn==0.30.0\n",
    )
    _write(
        repo / "backend/main.py",
        (
            "from fastapi import FastAPI\n\n"
            "app = FastAPI()\n\ndef health():\n    return {'ok': True}\n"
        ),
    )
    _write(repo / "README.md", "# Demo Service\n\nProvides a FastAPI health check API.\n")

    chroma = ChromaService(
        collection_name="test_prompt_grounding_e2e",
        upsert_batch_size=16,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    emb = LocalEmbeddingService(batch_size=8)

    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=400, min_chars=30, overlap_chars=40),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo), repository_id="acme/demo-api")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(semantic_search=semantic, bm25_service=bm25)

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "FastAPI is declared [requirements.txt]."

    res = rag.ask("acme/demo-api", "What technologies does this project use?")
    prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "REPOSITORY: acme/demo-api" in prompt
    assert "REPOSITORY PROFILE:" in prompt
    assert "FastAPI [requirements.txt]" in prompt
    assert "Cite As: [" in prompt
    ChatResponse.model_validate(res)
