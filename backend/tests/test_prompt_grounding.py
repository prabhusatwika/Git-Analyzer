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
    FileOmissionSummary,
    PackedContextResult,
    PackedContextUnit,
    build_citation_handle,
    format_context_unit,
)
from app.services.rag.prompt_service import (
    PromptService,
    _extract_nextjs_routes,
    _extract_valid_evidence,
    format_repository_profile_summary,
)
from app.services.rag.rag_service import (
    _MAX_BUDGET_REPACK_ATTEMPTS,
    _MAX_OMISSION_NOTES_TOTAL_CHARS,
    AggregatedFileOmission,
    RAGService,
    _aggregate_omissions,
    _format_omission_notes,
)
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


def test_feature_and_target_question_uses_narrow_ml_answer_instructions():
    prompt = PromptService().build_project_analysis_prompt(
        context=(
            "File: backend/app/services/prediction.py\n"
            "Cite As: [backend/app/services/prediction.py:L30-L44]\n"
            "features = ['rsi', 'macd']\ntarget = 'next_day_close'"
        ),
        question="What exact features and target variable are passed into the model?",
        intent="parameters",
    )

    assert "which model input features and target variable" in prompt
    assert "values used for X and y" in prompt
    assert "Do not list API/request parameters" in prompt
    assert "Hyperparameters" not in prompt
    assert "Model outputs" not in prompt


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

    # Missing evidence inside a technology must NOT present unsupported items as detected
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
    assert "CustomFramework" not in sparse_summary
    assert "Frameworks: None detected" in sparse_summary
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


def test_aggregate_omissions_combines_stages_preserves_repo_isolation_and_excludes_shown_ranges():
    # 1. Ordinary top-K retrieval with no omitted_by_file and no packing omissions -> empty
    clean_packed = PackedContextResult(
        units=(
            PackedContextUnit(
                file_path="src/app.py",
                language="python",
                repository_id="acme/repo-a",
                start_line=1,
                end_line=10,
                symbol_name="main",
                chunk_type="function",
                content="def main(): pass",
                rank=0,
                chunk_index=0,
                source_chunk_ids=("c1",),
            ),
        ),
        formatted_context="Context 1",
        context_used=1,
        sources=[{"file_path": "src/app.py", "repository_id": "acme/repo-a"}],
        budget_chars=5000,
        used_chars=120,
        raw_chunk_count=1,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )
    assert (
        _aggregate_omissions(
            default_repository="acme/repo-a",
            search_results={"metadatas": [[]], "omitted_by_file": {}},
            packed=clean_packed,
            priority_files=(),
        )
        == ()
    )

    # 2. Combine retrieval + packing omissions across two repos sharing src/app.py
    search_results = {
        "omitted_by_file": {
            ("acme/repo-a", "src/app.py"): {
                "repository_id": "acme/repo-a",
                "file_path": "src/app.py",
                "total_chunks": 5,
                "returned_chunks": 3,
                "omitted_chunks": 2,
                "omitted_line_ranges": ((10, 20), (50, 60)),
                "unranged_omitted_count": 1,
            },
            ("acme/repo-b", "src/app.py"): {
                "repository_id": "acme/repo-b",
                "file_path": "src/app.py",
                "total_chunks": 4,
                "returned_chunks": 2,
                "omitted_chunks": 2,
                "omitted_line_ranges": ((100, 120),),
                "unranged_omitted_count": 0,
            },
        }
    }
    packed = PackedContextResult(
        units=(
            # Unit covers lines 1-14 of repo-a/src/app.py, partially overlapping retrieval 10-20
            PackedContextUnit(
                file_path="src/app.py",
                language="python",
                repository_id="acme/repo-a",
                start_line=1,
                end_line=14,
                symbol_name="init",
                chunk_type="function",
                content="def init(): pass",
                rank=0,
                chunk_index=0,
                source_chunk_ids=("a1",),
            ),
        ),
        formatted_context="Context 1",
        context_used=1,
        sources=[{"file_path": "src/app.py", "repository_id": "acme/repo-a"}],
        budget_chars=5000,
        used_chars=150,
        raw_chunk_count=5,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=3,
        truncated_unit_count=0,
        omitted_files=(
            FileOmissionSummary(
                file_path="src/app.py",
                repository_id="acme/repo-a",
                total_candidate_chunks=3,
                retained_chunks=1,
                omitted_chunks=2,
                shown_line_ranges=((1, 14),),
                omitted_line_ranges=((15, 25), (50, 65)),
                unranged_omitted_count=1,
                all_chunks_omitted=False,
                has_inline_truncation=False,
                is_priority=True,
            ),
            FileOmissionSummary(
                file_path="src/app.py",
                repository_id="acme/repo-b",
                total_candidate_chunks=2,
                retained_chunks=0,
                omitted_chunks=2,
                shown_line_ranges=(),
                omitted_line_ranges=((130, 150),),
                unranged_omitted_count=0,
                all_chunks_omitted=True,
                has_inline_truncation=False,
                is_priority=False,
            ),
        ),
        omitted_file_ranges={
            ("acme/repo-a", "src/app.py"): ((15, 25), (50, 65)),
            ("acme/repo-b", "src/app.py"): ((130, 150),),
        },
    )

    combined = _aggregate_omissions(
        default_repository="acme/repo-a",
        search_results=search_results,
        packed=packed,
        priority_files=("src/app.py",),
    )
    assert len(combined) == 2

    repo_a, repo_b = combined
    assert repo_a.repository_id == "acme/repo-a"
    assert repo_a.is_priority is True
    assert repo_a.retrieval_omitted_chunks == 2
    assert repo_a.packing_omitted_chunks == 2
    assert repo_a.retrieval_unranged_count == 1
    assert repo_a.packing_unranged_count == 1
    # Shown 1-14 trims retrieval (10-20) -> 15-20, merged with packing (15-25) -> 15-25
    assert repo_a.omitted_line_ranges == ((15, 25), (50, 65))
    assert repo_a.all_chunks_omitted is False

    assert repo_b.repository_id == "acme/repo-b"
    assert repo_b.is_priority is False
    assert repo_b.retrieval_omitted_chunks == 2
    assert repo_b.packing_omitted_chunks == 2
    assert repo_b.omitted_line_ranges == ((100, 120), (130, 150))
    assert repo_b.all_chunks_omitted is True


def test_format_omission_notes_partial_full_unranged_and_bounded_determinism():
    # Pure inline-only truncation is already reported inline in Context N -> no duplicate note
    inline_only = AggregatedFileOmission(
        repository_id="acme/repo",
        file_path="src/inline.py",
        retained_chunks=1,
        has_inline_truncation=True,
        omitted_line_ranges=((20, 40),),
    )
    assert _format_omission_notes([inline_only]) == []

    # Partial vs full omitted priority vs unranged (never fabricates L... line numbers)
    partial = AggregatedFileOmission(
        repository_id="acme/repo",
        file_path="src/partial.py",
        retrieval_omitted_chunks=1,
        packing_omitted_chunks=1,
        packing_unranged_count=1,
        omitted_line_ranges=((40, 60),),
        retained_chunks=2,
        is_priority=True,
    )
    unranged_only = AggregatedFileOmission(
        repository_id="acme/repo",
        file_path="docs/notes.txt",
        retrieval_omitted_chunks=3,
        retrieval_unranged_count=3,
        omitted_line_ranges=(),
        retained_chunks=1,
    )
    full_dropped = AggregatedFileOmission(
        repository_id="acme/repo",
        file_path="src/missing_fit.py",
        packing_omitted_chunks=3,
        omitted_line_ranges=((1, 90),),
        retained_chunks=0,
        all_chunks_omitted=True,
        is_priority=True,
    )

    notes = _format_omission_notes([partial, unranged_only, full_dropped])
    assert len(notes) == 3
    assert "Partial file context for src/partial.py" in notes[0]
    assert "L40-L60" in notes[0]
    assert "1 section(s) without line bounds" in notes[0]
    assert "could not fit" not in notes[0]

    assert "Partial file context for docs/notes.txt" in notes[1]
    assert "3 omitted section(s) without line bounds" in notes[1]
    assert ":L" not in notes[1]
    assert "lines L" not in notes[1]

    assert "Requested file src/missing_fit.py could not fit in the final context budget" in notes[2]
    assert "L1-L90" in notes[2]
    assert "Partial file context" not in notes[2]

    # Many fragmented ranges across many files stay deterministic & bounded
    many_ranges = tuple((i * 10 + 1, i * 10 + 5) for i in range(12))
    many_files = [
        AggregatedFileOmission(
            repository_id="acme/repo",
            file_path=f"src/mod_{idx}.py",
            packing_omitted_chunks=2,
            omitted_line_ranges=many_ranges,
            retained_chunks=1,
        )
        for idx in range(7)
    ]
    bounded_1 = _format_omission_notes(many_files)
    bounded_2 = _format_omission_notes(many_files)
    assert bounded_1 == bounded_2
    assert len(bounded_1) == 5  # 4 detailed files + 1 concise summary line
    assert "+8 more range(s)" in bounded_1[0]
    assert "Context omissions also occurred in 3 additional file(s)" in bounded_1[-1]
    assert sum(len(n) for n in bounded_1) <= _MAX_OMISSION_NOTES_TOTAL_CHARS


def test_rag_ask_omission_notes_conditional_repack_and_budget_safety(monkeypatch):
    import app.services.rag.rag_service as rag_mod

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "src/prio.py",
        "src/extra.py",
    ]
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    # 1. Zero repacks when packed output easily fits inside final budget
    small_payload = {
        "ids": [["c1"]],
        "documents": [["def ok():\n    return 1"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "src/prio.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "ok",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    mock_search.search.return_value = small_payload
    mock_search.retrieve_by_files_payload.return_value = small_payload

    pack_calls = []
    real_pack = rag_mod.pack_context

    def _spy_pack(*args, **kwargs):
        res = real_pack(*args, **kwargs)
        pack_calls.append((kwargs.get("max_context_chars"), res.used_chars, res.context_used))
        return res

    monkeypatch.setattr(rag_mod, "pack_context", _spy_pack)

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = "Ok [src/prio.py:L1-L2]."

    # General NL search without omissions -> 1 pack call, no RETRIEVAL NOTES heading
    res_nl = rag.ask("acme/repo", "What does ok do?")
    assert res_nl["context_used"] == 1
    assert len(pack_calls) == 1
    nl_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" not in nl_prompt

    # 2. Targeted retrieval with retrieval-stage omissions + packing omissions on tight budget
    pack_calls.clear()
    rag.llm_service.generate_answer.reset_mock()

    many_chunks_payload = {
        "ids": [[f"c{i}" for i in range(1, 7)]],
        "documents": [
            [f"def fn_{i}():\n    val_{i} = '{'x' * 340}'\n    return val_{i}" for i in range(1, 7)]
        ],
        "metadatas": [
            [
                {
                    "repository_id": "acme/repo",
                    "file_path": "src/prio.py",
                    "language": "python",
                    "start_line": (i - 1) * 10 + 1,
                    "end_line": i * 10,
                    "symbol_name": f"fn_{i}",
                    "chunk_type": "function",
                }
                for i in range(1, 7)
            ]
        ],
        "distances": [[0.05 * i for i in range(1, 7)]],
        "omitted_by_file": {
            "src/prio.py": {
                "file_path": "src/prio.py",
                "total_chunks": 8,
                "returned_chunks": 6,
                "omitted_chunks": 2,
                "omitted_line_ranges": ((61, 80),),
                "unranged_omitted_count": 0,
            }
        },
    }
    mock_search.retrieve_by_files_payload.return_value = many_chunks_payload

    # Set tight num_ctx so pre-pack notes leave room for ~3 chunks while omitting others,
    # keeping prompt + notes + context safely within budget.
    rag.llm_service.num_ctx = 2688
    tight_res = rag.ask("acme/repo", "Explain src/prio.py")
    assert tight_res["context_used"] >= 1
    assert len(pack_calls) <= 1 + _MAX_BUDGET_REPACK_ATTEMPTS
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" in sent_prompt
    assert "Partial file context for src/prio.py" in sent_prompt
    assert "6 chunk(s) omitted due to retrieval limit and context budget" in sent_prompt
    assert "L21-L80" in sent_prompt
    assert "NOTICE & LIMITATION GUARDRAILS:" in sent_prompt

    # Verify total prompt + system prompt tokens respect num_ctx strictly
    effective_reserve = min(settings.RAG_RESPONSE_TOKEN_RESERVE, 2688 // 2)
    available_chars = int(
        (2688 - effective_reserve) * settings.RAG_CHARS_PER_TOKEN_ESTIMATE
    )
    assert len(LLMService.SYSTEM_PROMPT) + len(sent_prompt) <= available_chars + 16

    # Explicitly force a post-pack note budget shrink (pre-pack had 0 omission notes,
    # post-pack creates an omission note that drops final_budget below packed.used_chars)
    pack_calls.clear()
    rag.llm_service.generate_answer.reset_mock()
    monkeypatch.setattr(settings, "RAG_MAX_CONTEXT_CHARS", 10000)
    two_chunk_no_ret_omit = {
        "ids": [["p1", "p2", "p3"]],
        "documents": [
            [
                f"def part_{i}():\n    data = '{'a' * 520}'\n    return data"
                for i in (1, 2, 3)
            ]
        ],
        "metadatas": [
            [
                {
                    "repository_id": "acme/repo",
                    "file_path": "src/prio.py",
                    "language": "python",
                    "start_line": (i - 1) * 10 + 1,
                    "end_line": i * 10,
                    "symbol_name": f"part_{i}",
                    "chunk_type": "function",
                }
                for i in (1, 2, 3)
            ]
        ],
        "distances": [[0.1, 0.2, 0.3]],
    }
    mock_search.retrieve_by_files_payload.return_value = two_chunk_no_ret_omit
    # Pick num_ctx=2300: initial overhead (~1776 chars) allows ~1412 context chars (2 chunks fit,
    # 3rd dropped -> packing omission note + guardrails shrink budget to ~775 -> forces repack)
    rag.llm_service.num_ctx = 2300
    repack_res = rag.ask("acme/repo", "Explain src/prio.py")
    assert repack_res["context_used"] == 1
    assert len(pack_calls) == 2  # Exactly 1 conditional repack occurred!
    repack_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" in repack_prompt
    assert "Partial file context for src/prio.py" in repack_prompt

    # 3. Extreme tiny num_ctx -> refuses cleanly without calling LLM
    pack_calls.clear()
    rag.llm_service.generate_answer.reset_mock()
    rag.llm_service.num_ctx = 128
    extreme_res = rag.ask("acme/repo", "Explain src/prio.py")
    assert extreme_res["context_used"] == 0
    assert extreme_res["sources"] == []
    assert "budget is too small" in extreme_res["answer"].lower()
    rag.llm_service.generate_answer.assert_not_called()

    # 4. Pathological shrinking budget never exceeds _MAX_BUDGET_REPACK_ATTEMPTS retries
    pack_calls.clear()
    rag.llm_service.generate_answer.reset_mock()
    rag.llm_service.num_ctx = 4096
    budget_seq = iter([1000, 900, 800, 700, 600, 500])

    def _mock_shrinking_budget(**_kwargs):
        return next(budget_seq, 500)

    monkeypatch.setattr(
        rag_mod,
        "pack_context",
        lambda *a, **kw: PackedContextResult(
            units=(),
            formatted_context="Context 1",
            context_used=1,
            sources=[{"file_path": "src/prio.py"}],
            budget_chars=kw.get("max_context_chars", 0),
            used_chars=950,
            raw_chunk_count=1,
            dropped_empty_count=0,
            deduplicated_count=0,
            merged_count=0,
            dropped_budget_count=0,
            truncated_unit_count=0,
        ),
    )
    monkeypatch.setattr(rag, "_compute_context_budget", _mock_shrinking_budget)
    bounded_res = rag.ask("acme/repo", "Explain src/prio.py")
    assert bounded_res["context_used"] == 0
    rag.llm_service.generate_answer.assert_not_called()


def test_prompt_service_partial_context_guardrails_independent_of_missing_notes():
    ps = PromptService()
    assert "omitted files, chunks, or line ranges" in ps.SYSTEM_PROMPT.lower()

    prompt = ps.build_file_prompt(
        context="Context 1:\nFile: src/app.py\nCite As: [src/app.py:L1-L10]\ndef f(): pass",
        question="Explain src/app.py and non_existent.py",
        repository_name="acme/repo",
        retrieval_notes=[
            "[NOTE: Requested file(s) not found in indexed repository manifest: non_existent.py]",
            (
                "[NOTE: Partial file context for src/app.py: 2 chunk(s) omitted due to "
                "context budget (omitted lines L11-L40). Do not assume omitted code.]"
            ),
        ],
    )
    assert "NOTICE & LIMITATION GUARDRAILS:" in prompt
    assert "missing/unfound file" in prompt.lower()
    expected_phrase = (
        "treat retrieval notes as authoritative information about retrieval limitations"
    )
    assert expected_phrase in prompt.lower()
    assert "never claim to have inspected or invent details for omitted files" in prompt.lower()


def test_aggregate_omissions_ignores_foreign_repo_is_priority_bypass():
    # Even if FileOmissionSummary for secondary repo deliberately has is_priority=True,
    # _aggregate_omissions must keep is_priority=False when repository_id != default_repository.
    foreign_first_packed = PackedContextResult(
        units=(),
        formatted_context="",
        context_used=0,
        sources=[],
        budget_chars=5000,
        used_chars=0,
        raw_chunk_count=4,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=4,
        truncated_unit_count=0,
        omitted_files=(
            FileOmissionSummary(
                file_path="src/app.py",
                repository_id="acme/repo-b",
                total_candidate_chunks=2,
                retained_chunks=0,
                omitted_chunks=2,
                omitted_line_ranges=((1, 20),),
                all_chunks_omitted=True,
                is_priority=True,
            ),
            FileOmissionSummary(
                file_path="SRC/APP.PY",
                repository_id="ACME/REPO-A",
                total_candidate_chunks=2,
                retained_chunks=1,
                omitted_chunks=1,
                shown_line_ranges=((1, 10),),
                omitted_line_ranges=((11, 25),),
                all_chunks_omitted=False,
                is_priority=False,
            ),
        ),
        omitted_file_ranges={
            ("acme/repo-b", "src/app.py"): ((1, 20),),
            ("ACME/REPO-A", "SRC/APP.PY"): ((11, 25),),
        },
    )

    combined = _aggregate_omissions(
        default_repository="acme/repo-a",
        search_results={"metadatas": [[]], "omitted_by_file": {}},
        packed=foreign_first_packed,
        priority_files=("src/app.py",),
    )
    assert len(combined) == 2

    # Priority file in default repository sorts first and keeps is_priority=True
    first, second = combined
    assert first.repository_id == "ACME/REPO-A"
    assert first.file_path == "SRC/APP.PY"
    assert first.is_priority is True

    # Secondary repository entry cannot inherit priority status via FileOmissionSummary.is_priority
    assert second.repository_id == "acme/repo-b"
    assert second.file_path == "src/app.py"
    assert second.is_priority is False


def test_format_omission_notes_strictly_enforces_900_char_cap():
    def _assert_valid_syntax(notes_list: list[str]) -> None:
        assert notes_list
        assert len(notes_list) <= 5  # At most 4 detailed notes + 1 spillover note
        assert sum(len(n) for n in notes_list) <= _MAX_OMISSION_NOTES_TOTAL_CHARS
        for note in notes_list:
            assert note.startswith("[NOTE: ")
            assert note.endswith("]")

    # 1. Single exceptionally long file path (1500+ chars) -> capped <= 900, intact tail & syntax
    huge_path = "services/" + ("nested_segment/" * 95) + "critical_handler.py"
    single_long = [
        AggregatedFileOmission(
            repository_id="acme/repo-a",
            file_path=huge_path,
            packing_omitted_chunks=3,
            omitted_line_ranges=((10, 40),),
            retained_chunks=1,
        )
    ]
    single_notes = _format_omission_notes(single_long)
    _assert_valid_syntax(single_notes)
    assert len(single_notes) == 1
    assert "critical_handler.py" in single_notes[0]
    assert "L10-L40" in single_notes[0]
    assert "..." in single_notes[0]
    assert single_notes == _format_omission_notes(single_long)

    # 2. Multiple long paths across multiple repositories -> repo prefixes + total <= 900
    multi_repo_long = [
        AggregatedFileOmission(
            repository_id=f"acme/repo-{suffix}",
            file_path=("very_long_pkg/" * 25) + f"module_{suffix}.py",
            retrieval_omitted_chunks=2,
            packing_omitted_chunks=1,
            omitted_line_ranges=((1, 20), (30, 50)),
            retained_chunks=1,
        )
        for suffix in ("alpha", "beta", "gamma", "delta")
    ]
    multi_notes_a = _format_omission_notes(multi_repo_long)
    multi_notes_b = _format_omission_notes(multi_repo_long)
    assert multi_notes_a == multi_notes_b
    _assert_valid_syntax(multi_notes_a)
    assert "acme/repo-alpha:" in multi_notes_a[0]
    assert "module_alpha.py" in multi_notes_a[0]

    # 3. Many omitted files with long names requiring spillover summary -> total <= 900
    many_long_spillover = [
        AggregatedFileOmission(
            repository_id="acme/repo-one" if idx % 2 == 0 else "acme/repo-two",
            file_path=("backend/deep_subdir/" * 8) + f"service_file_{idx}.py",
            packing_omitted_chunks=2,
            omitted_line_ranges=((5, 25),),
            retained_chunks=0 if idx == 0 else 1,
            all_chunks_omitted=(idx == 0),
        )
        for idx in range(9)
    ]
    spill_1 = _format_omission_notes(many_long_spillover)
    spill_2 = _format_omission_notes(many_long_spillover)
    assert spill_1 == spill_2
    _assert_valid_syntax(spill_1)
    assert any("Context omissions also occurred" in n for n in spill_1)
    assert spill_1[-1].endswith("Answer only from shown evidence.]")

    # 4. Exact 900-character boundary (single-note exact 900 vs 901 trigger)
    probe = _format_omission_notes(
        [
            AggregatedFileOmission(
                repository_id="acme/repo",
                file_path="X",
                packing_omitted_chunks=1,
                retained_chunks=1,
            )
        ]
    )[0]
    overhead = len(probe) - 1
    exact_path_len = _MAX_OMISSION_NOTES_TOTAL_CHARS - overhead
    exact_entry = [
        AggregatedFileOmission(
            repository_id="acme/repo",
            file_path="a" * exact_path_len,
            packing_omitted_chunks=1,
            retained_chunks=1,
        )
    ]
    exact_notes = _format_omission_notes(exact_entry)
    assert len(exact_notes) == 1
    assert len(exact_notes[0]) == _MAX_OMISSION_NOTES_TOTAL_CHARS
    assert "..." not in exact_notes[0]

    over_by_one_entry = [
        AggregatedFileOmission(
            repository_id="acme/repo",
            file_path="a" * (exact_path_len + 1),
            packing_omitted_chunks=1,
            retained_chunks=1,
        )
    ]
    over_notes = _format_omission_notes(over_by_one_entry)
    _assert_valid_syntax(over_notes)
    assert "..." in over_notes[0]

    # Exact 900-char boundary across multiple notes + spillover
    two_item_exact = [
        AggregatedFileOmission(
            repository_id="acme/repo",
            file_path="m" * 670,
            packing_omitted_chunks=1,
            retained_chunks=1,
        ),
        AggregatedFileOmission(
            repository_id="acme/repo",
            file_path="n" * 60,
            packing_omitted_chunks=1,
            retained_chunks=1,
        ),
    ]
    two_notes_1 = _format_omission_notes(two_item_exact)
    two_notes_2 = _format_omission_notes(two_item_exact)
    assert two_notes_1 == two_notes_2
    _assert_valid_syntax(two_notes_1)


def test_stage2c5_summary_dedup_categories_empty_placeholders_and_nextjs_routes_gating():
    # Legacy/mixed profile where TypeScript appeared in both frameworks and technologies
    # and ESLint was placed in frameworks: summary must deduplicate, re-bucket, tag
    # ecosystems, clearly represent empty categories, distinguish entrypoints vs routes,
    # and derive Next.js routes ONLY when Next.js is evidenced.
    legacy_mixed = RepositoryProfile(
        repository_id="acme/legacy-fullstack",
        repository_name="legacy-fullstack",
        languages=[
            LanguageSummary(
                name="python",
                file_count=8,
                total_size_bytes=2000,
                extensions=[".py"],
                sample_files=["backend/app/main.py"],
            ),
            LanguageSummary(
                name="typescript",
                file_count=10,
                total_size_bytes=3000,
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
                    EvidenceItem(source="frontend/package.json", detail="npm dependency 'next'")
                ],
            ),
            DetectedTechnology(
                name="ESLint",
                category="linter",
                evidence=[
                    EvidenceItem(
                        source="frontend/package.json",
                        detail="npm dev dependency 'eslint'",
                    )
                ],
            ),
            DetectedTechnology(
                name="TypeScript",
                category="language",
                evidence=[
                    EvidenceItem(
                        source="frontend/package.json",
                        detail="npm dev dependency 'typescript'",
                    )
                ],
            ),
        ],
        technologies=[
            DetectedTechnology(
                name="HTTPX",
                category="http_client",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'httpx'",
                    )
                ],
            ),
            DetectedTechnology(
                name="pandas",
                category="data_processing",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'pandas'",
                    )
                ],
            ),
            DetectedTechnology(
                name="TypeScript",
                category="language",
                evidence=[
                    EvidenceItem(
                        source="frontend/package.json",
                        detail="npm dev dependency 'typescript'",
                    )
                ],
            ),
        ],
        databases=[],
        package_managers=["pip", "npm"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=18,
            directory_count=4,
            files=[
                "frontend/src/app/page.tsx",
                "frontend/src/app/(workspace)/dashboard/page.tsx",
                "frontend/src/app/stocks/[symbol]/page.tsx",
                "frontend/src/app/api/health/route.ts",
                "frontend/src/pages/_app.tsx",
            ],
            subdirectories=[],
        ),
        file_statistics=FileStatistics(total_files=18, total_size_bytes=5000, skipped_files=0),
        entry_points=[
            EntryPointInfo(
                path="backend/app/main.py",
                kind="api_server",
                reason="FastAPI app instance",
                symbol="app",
            )
        ],
        configuration_files=["backend/requirements.txt", "frontend/package.json"],
        infrastructure_files=[],
        database_files=[],
        documentation_files=[],
        readme=ReadmeSummary(),
    )

    summary = format_repository_profile_summary(legacy_mixed, max_chars=1200)
    assert len(summary) <= 1200
    assert summary.count("TypeScript [frontend/package.json]") == 1
    assert "Developer Tools: ESLint [frontend/package.json] (npm linter)" in summary
    assert "TypeScript [frontend/package.json] (npm tooling)" in summary
    assert "Technologies: HTTPX [backend/requirements.txt] (Python http_client)" in summary
    assert "pandas [backend/requirements.txt] (Python data)" in summary
    assert "Databases: None detected" in summary
    assert "Infrastructure: None detected" in summary
    assert "Testing Tools: None detected" in summary
    assert "Entry Points (files, not URL routes): [backend/app/main.py] (api_server)" in summary
    assert "Next.js Routes:" in summary
    assert "/ [frontend/src/app/page.tsx]" in summary
    assert "/dashboard [frontend/src/app/(workspace)/dashboard/page.tsx]" in summary
    assert "/stocks/[symbol] [frontend/src/app/stocks/[symbol]/page.tsx]" in summary
    assert "/api/health (API) [frontend/src/app/api/health/route.ts]" in summary
    assert "_app.tsx" not in summary

    # Without Next.js framework evidence, React/Flask repos must NOT emit Next.js routes
    non_nextjs = legacy_mixed.model_copy(
        update={
            "frameworks": [
                DetectedTechnology(
                    name="Flask",
                    category="backend_framework",
                    evidence=[
                        EvidenceItem(
                            source="requirements.txt",
                            detail="Python dependency 'flask'",
                        )
                    ],
                )
            ]
        }
    )
    non_next_summary = format_repository_profile_summary(non_nextjs, max_chars=1200)
    assert "Next.js Routes:" not in non_next_summary


def test_stage2c5_prompt_grounding_enforces_layer_and_entrypoint_boundaries():
    ps = PromptService()
    ctx = (
        "File: backend/requirements.txt\n"
        "Cite As: [backend/requirements.txt:L1-L3]\n\n"
        "fastapi==0.115.0\nhttpx==0.27.2\npandas==2.2.3"
    )
    repo_prompt = ps.build_repository_prompt(ctx, "Summarize this repository")
    tech_prompt = ps.build_project_analysis_prompt(
        ctx, "What technologies are used?", "technology"
    )
    arch_prompt = ps.build_project_analysis_prompt(
        ctx, "Explain architecture", "architecture"
    )

    assert "omit empty" in repo_prompt.lower()
    assert "entry points" in repo_prompt.lower()
    assert "not http url routes" in repo_prompt.lower()

    assert "omit all others" in tech_prompt.lower()
    assert "python http clients in backend / apis" in tech_prompt.lower()
    assert "duplicate headings" in tech_prompt.lower()

    assert "file entry points, not http url routes" in arch_prompt.lower()
    assert "never apply one framework's routing conventions" in arch_prompt.lower()

    for p in (repo_prompt, tech_prompt, arch_prompt):
        low = p.lower()
        assert "firebase" not in low
        assert "firestore" not in low
        assert "expo" not in low


def test_stage2c5_rejects_empty_and_malformed_technology_evidence():
    # Technology items with empty, missing, non-sequence, or malformed evidence
    # must NOT appear in formatted summaries; validly evidenced items preserve citations
    # and stay bounded.
    profile = SimpleNamespace(
        repository_id="acme/evidence-strict",
        repository_name="evidence-strict",
        languages=[],
        frameworks=[
            SimpleNamespace(name="GhostEmpty", category="backend_framework", evidence=[]),
            SimpleNamespace(name="GhostNone", category="backend_framework", evidence=None),
            SimpleNamespace(
                name="GhostScalar", category="frontend_framework", evidence="package.json"
            ),
            SimpleNamespace(
                name="FastAPI",
                category="backend_framework",
                evidence=[
                    None,
                    {"source": "  ", "detail": "Python dependency 'fastapi'"},
                    {"source": "requirements\x00.txt", "detail": "nul injected source"},
                    {"source": "requirements\t.txt", "detail": "tab injected source"},
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'fastapi'",
                    ),
                ],
            ),
        ],
        technologies=[
            SimpleNamespace(
                name="GhostWhitespace",
                category="linter",
                evidence=[{"source": "   ", "detail": "npm dev dependency"}],
            ),
            SimpleNamespace(
                name="GhostNul",
                category="runtime",
                evidence=[{"source": "backend/app.py\x00.txt", "detail": "nul byte path"}],
            ),
            SimpleNamespace(
                name="GhostTab",
                category="runtime",
                evidence=[{"source": "backend/\tapp.py", "detail": "tab control char"}],
            ),
            SimpleNamespace(
                name="GhostOtherCtrl",
                category="runtime",
                evidence=[{"source": "backend/app\x1b.py", "detail": "escape control char"}],
            ),
            SimpleNamespace(
                name="GhostNoDetail",
                category="build_tool",
                evidence=[{"source": "package.json", "detail": "   "}],
            ),
            SimpleNamespace(
                name="GhostNonString",
                category="runtime",
                evidence=[{"source": 123, "detail": "valid detail"}],
            ),
            SimpleNamespace(
                name="GhostTraversal",
                category="runtime",
                evidence=[{"source": "../secrets.txt", "detail": "bad path"}],
            ),
            SimpleNamespace(
                name="GhostBrackets",
                category="runtime",
                evidence=[{"source": "pkg[0].json", "detail": "bad brackets"}],
            ),
        ],
        databases=[
            SimpleNamespace(
                name="GhostDB",
                category="database",
                evidence=[SimpleNamespace(source="docker-compose.yml", detail="")],
            )
        ],
        package_managers=[],
        entry_points=[],
        configuration_files=["backend/requirements.txt"],
        infrastructure_files=[],
        database_files=[],
        file_statistics=SimpleNamespace(total_files=2),
        readme=None,
    )

    summary = format_repository_profile_summary(profile, max_chars=1200)
    assert len(summary) <= 1200
    for forbidden in (
        "GhostEmpty",
        "GhostNone",
        "GhostScalar",
        "GhostWhitespace",
        "GhostNul",
        "GhostTab",
        "GhostOtherCtrl",
        "GhostNoDetail",
        "GhostNonString",
        "GhostTraversal",
        "GhostBrackets",
        "GhostDB",
    ):
        assert forbidden not in summary

    assert _extract_valid_evidence(profile.technologies[1]) == []
    assert _extract_valid_evidence(profile.technologies[2]) == []
    assert _extract_valid_evidence(profile.technologies[3]) == []
    assert _extract_valid_evidence(profile.frameworks[3]) == [
        {"source": "backend/requirements.txt", "detail": "Python dependency 'fastapi'"}
    ]
    assert "Frameworks: FastAPI [backend/requirements.txt] (Python backend)" in summary
    assert "Databases: None detected" in summary
    assert "Infrastructure: None detected" in summary
    assert "Testing Tools: None detected" in summary
    assert "Developer Tools: None detected" in summary


def test_stage2c5_nextjs_route_gating_requires_valid_nextjs_evidence():
    tree = DirectoryNode(
        name=".",
        path=".",
        file_count=3,
        directory_count=2,
        files=[
            "frontend/src/app/page.tsx",
            "frontend/src/app/dashboard/page.tsx",
        ],
        subdirectories=[],
    )
    base_kwargs = {
        "repository_id": "acme/nextjs-gating",
        "repository_name": "nextjs-gating",
        "languages": [],
        "technologies": [],
        "databases": [],
        "package_managers": ["npm"],
        "directory_tree": tree,
        "file_statistics": FileStatistics(total_files=3, total_size_bytes=500, skipped_files=0),
        "entry_points": [],
        "configuration_files": ["frontend/package.json"],
        "infrastructure_files": [],
        "database_files": [],
        "documentation_files": [],
        "readme": ReadmeSummary(),
    }

    # 1. Next.js present by name only with empty evidence -> routes & framework suppressed
    unverified_next = RepositoryProfile(
        **base_kwargs,
        frameworks=[
            DetectedTechnology(name="Next.js", category="fullstack_framework", evidence=[])
        ],
    )
    assert _extract_nextjs_routes(unverified_next) == []
    unverified_summary = format_repository_profile_summary(unverified_next, max_chars=1200)
    assert "Next.js" not in unverified_summary
    assert "Next.js Routes:" not in unverified_summary

    # 2. Next.js with malformed evidence -> routes suppressed
    malformed_next = SimpleNamespace(
        **base_kwargs,
        frameworks=[
            SimpleNamespace(
                name="Next.js",
                category="fullstack_framework",
                evidence=[{"source": "frontend/package.json", "detail": "   "}],
            )
        ],
    )
    assert _extract_nextjs_routes(malformed_next) == []
    malformed_summary = format_repository_profile_summary(malformed_next, max_chars=1200)
    assert "Next.js Routes:" not in malformed_summary

    # 3. Validly evidenced Next.js -> routes extracted and summary cites source cleanly
    verified_next = RepositoryProfile(
        **base_kwargs,
        frameworks=[
            DetectedTechnology(
                name="Next.js",
                category="fullstack_framework",
                evidence=[
                    EvidenceItem(source="frontend/package.json", detail="npm dependency 'next'")
                ],
            )
        ],
    )
    assert _extract_nextjs_routes(verified_next) == [
        "/ [frontend/src/app/page.tsx]",
        "/dashboard [frontend/src/app/dashboard/page.tsx]",
    ]
    verified_summary = format_repository_profile_summary(verified_next, max_chars=1200)
    assert "Next.js [frontend/package.json] (npm fullstack)" in verified_summary
    assert verified_summary
    assert (
        "Next.js Routes: / [frontend/src/app/page.tsx], "
        "/dashboard [frontend/src/app/dashboard/page.tsx]"
    ) in verified_summary


def test_stage31_prompt_examples_remove_outer_backticks_and_forbid_inline_code_wrapping():
    ps = PromptService()
    ctx = "File: backend/app/main.py\nCite As: [backend/app/main.py:L1-L10]\n\napp = None"

    sys_low = ps.SYSTEM_PROMPT.lower()
    assert "`[backend/app/main.py:l10-l25]`" not in sys_low
    assert "`[package.json]`" not in sys_low
    assert "[backend/app/main.py:L10-L25]" in ps.SYSTEM_PROMPT
    assert "[package.json]" in ps.SYSTEM_PROMPT
    assert "backtick" in sys_low

    prompts = [
        ps.build_repository_prompt(ctx, "Summarize repo"),
        ps.build_project_analysis_prompt(ctx, "Explain tech", "technology"),
        ps.build_file_prompt(ctx, "Explain backend/app/main.py"),
        ps.build_code_prompt(ctx, "What does app do?"),
        ps.build_debugging_prompt(ctx, "Why does app fail?"),
    ]
    for prompt in prompts:
        assert "`[path:L10-L25]`" not in prompt
        assert "`[path]`" not in prompt
        assert "[path:L10-L25] or [path]" in prompt
        assert "without backticks" in prompt.lower()


def test_multi_part_and_false_premise_prompt_rules():
    ps = PromptService()
    sys_low = ps.SYSTEM_PROMPT.lower()
    assert "multi-part" in sys_low
    assert "false premise" in sys_low
    assert "unretrieved" in sys_low
    assert "never in a footer" in sys_low

    ctx = "File: backend/app/main.py\nCite As: [backend/app/main.py:L1-L10]\n\ndef run(): pass"
    file_prompt = ps.build_file_prompt(ctx, "Explain backend/app/main.py")
    fp_low = file_prompt.lower()
    assert "multi-part" in fp_low
    assert "false premise" in fp_low
    assert "never in a footer" in fp_low
    assert "unretrieved" in fp_low
    assert "cover context through final lines" in fp_low

    imp_prompt = ps.build_project_analysis_prompt(ctx, "Suggest improvements", "improvements")
    imp_low = imp_prompt.lower()
    assert (
        "never claim tests, documentation, validation, or error handling are absent"
        in imp_low
    )
    assert "merely because they were not included in retrieved context" in imp_low


def test_tight_num_ctx_2048_retains_unit_with_omission_note():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/risk.py"]
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    payload = {
        "ids": [["c1", "c2"]],
        "documents": [[
            "def calculate_var():\n    return 0.05\n",
            "def calculate_cvar():\n    return 0.08\n",
        ]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/risk.py",
                "language": "python",
                "start_line": 1,
                "end_line": 25,
                "symbol_name": "calculate_var",
                "chunk_type": "function",
            },
            {
                "repository_id": "acme/repo",
                "file_path": "backend/app/routers/risk.py",
                "language": "python",
                "start_line": 26,
                "end_line": 50,
                "symbol_name": "calculate_cvar",
                "chunk_type": "function",
            },
        ]],
        "distances": [[0.1, 0.2]],
        "omitted_by_file": {
            "backend/app/routers/risk.py": {
                "file_path": "backend/app/routers/risk.py",
                "total_chunks": 5,
                "returned_chunks": 2,
                "omitted_chunks": 3,
                "omitted_line_ranges": ((51, 120),),
                "unranged_omitted_count": 0,
            }
        },
    }
    mock_search.retrieve_by_files_payload.return_value = payload

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 2048
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "The risk router computes VaR [backend/app/routers/risk.py:L1-L25]."
    )

    res = rag.ask("acme/repo", "Explain backend/app/routers/risk.py")
    assert res["context_used"] >= 1
    assert "budget is too small" not in res["answer"].lower()
    sent_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "RETRIEVAL NOTES:" in sent_prompt
    assert "Partial file context for backend/app/routers/risk.py" in sent_prompt
