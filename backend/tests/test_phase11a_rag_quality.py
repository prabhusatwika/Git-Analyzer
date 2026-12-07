from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.schemas.repo_profile import (
    DirectoryNode,
    EntryPointInfo,
    FileStatistics,
    ReadmeSummary,
    RepositoryProfile,
)
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassifier,
)
from app.services.rag.citation_verifier import verify_citations
from app.services.rag.context_packer import PackedContextResult, PackedContextUnit
from app.services.rag.prompt_service import PromptService
from app.services.rag.question_classifier import QuestionClassifier
from app.services.rag.rag_service import (
    RAGService,
    _clean_answer_artifacts,
    _collect_all_directory_nodes,
    _directory_profile_status,
    _find_directory_node,
    _format_directory_tree,
    _get_root_level_files,
)


def _load_stock_price_profile() -> RepositoryProfile:
    # Use deterministic synthetic evidence instead of reading application storage.
    return RepositoryProfile(
        schema_version="1.0",
        repository_id="prabhusatwika/stock-price-prediction",
        repository_name="stock-price-prediction",
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
        package_managers=["npm", "pip"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=7,
            directory_count=2,
            important_files=["package.json", "README.md", "next.config.ts"],
            files=[
                "package.json",
                "README.md",
                "next.config.ts",
                "tsconfig.json",
                "eslint.config.mjs",
                "postcss.config.mjs",
                ".gitignore",
            ],
            omitted_file_count=0,
            subdirectories=[
                DirectoryNode(
                    name="backend",
                    path="backend",
                    file_count=1,
                    directory_count=1,
                    important_files=["backend/requirements.txt"],
                    files=["backend/requirements.txt"],
                    omitted_file_count=0,
                    subdirectories=[
                        DirectoryNode(
                            name="app",
                            path="backend/app",
                            file_count=4,
                            directory_count=3,
                            important_files=["backend/app/main.py"],
                            files=["backend/app/main.py", "backend/app/config.py"],
                            omitted_file_count=0,
                            subdirectories=[
                                DirectoryNode(
                                    name="routers",
                                    path="backend/app/routers",
                                    file_count=3,
                                    directory_count=0,
                                    important_files=["backend/app/routers/prediction.py"],
                                    files=[
                                        "backend/app/routers/prediction.py",
                                        "backend/app/routers/stocks.py",
                                    ],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                                DirectoryNode(
                                    name="services",
                                    path="backend/app/services",
                                    file_count=5,
                                    directory_count=0,
                                    important_files=["backend/app/services/prediction_service.py"],
                                    files=[
                                        "backend/app/services/prediction_service.py",
                                        "backend/app/services/sentiment_service.py",
                                    ],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                                DirectoryNode(
                                    name="schemas",
                                    path="backend/app/schemas",
                                    file_count=3,
                                    directory_count=0,
                                    important_files=["backend/app/schemas/stock.py"],
                                    files=["backend/app/schemas/stock.py"],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                            ],
                            truncated=False,
                        )
                    ],
                    truncated=False,
                ),
                DirectoryNode(
                    name="src",
                    path="src",
                    file_count=0,
                    directory_count=2,
                    important_files=[],
                    files=[],
                    omitted_file_count=0,
                    subdirectories=[
                        DirectoryNode(
                            name="app",
                            path="src/app",
                            file_count=3,
                            directory_count=1,
                            important_files=["src/app/layout.tsx"],
                            files=["src/app/layout.tsx", "src/app/globals.css"],
                            omitted_file_count=0,
                            subdirectories=[
                                DirectoryNode(
                                    name="dashboard",
                                    path="src/app/dashboard",
                                    file_count=1,
                                    directory_count=0,
                                    important_files=["src/app/dashboard/page.tsx"],
                                    files=["src/app/dashboard/page.tsx"],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                )
                            ],
                            truncated=False,
                        ),
                        DirectoryNode(
                            name="components",
                            path="src/components",
                            file_count=1,
                            directory_count=3,
                            important_files=[],
                            files=["src/components/theme-provider.tsx"],
                            omitted_file_count=0,
                            subdirectories=[
                                DirectoryNode(
                                    name="landing",
                                    path="src/components/landing",
                                    file_count=2,
                                    directory_count=0,
                                    important_files=["src/components/landing/hero.tsx"],
                                    files=["src/components/landing/hero.tsx"],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                                DirectoryNode(
                                    name="dashboard",
                                    path="src/components/dashboard",
                                    file_count=4,
                                    directory_count=0,
                                    important_files=["src/components/dashboard/chart.tsx"],
                                    files=["src/components/dashboard/chart.tsx"],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                                DirectoryNode(
                                    name="layout",
                                    path="src/components/layout",
                                    file_count=2,
                                    directory_count=0,
                                    important_files=["src/components/layout/navbar.tsx"],
                                    files=["src/components/layout/navbar.tsx"],
                                    omitted_file_count=0,
                                    subdirectories=[],
                                    truncated=False,
                                ),
                            ],
                            truncated=False,
                        ),
                    ],
                    truncated=False,
                ),
            ],
            truncated=False,
        ),
        file_statistics=FileStatistics(
            total_files=35,
            total_size_bytes=100000,
            skipped_files=0,
            skipped_reasons={},
            by_category={"source": 30, "config": 5},
            by_extension={".ts": 10, ".tsx": 15, ".py": 10},
        ),
        entry_points=[
            EntryPointInfo(
                path="backend/app/main.py",
                kind="application",
                reason="Backend application entry point",
            ),
            EntryPointInfo(
                path="src/app/layout.tsx",
                kind="application",
                reason="Frontend application entry point",
            ),
        ],
        configuration_files=[
            "package.json",
            "next.config.ts",
            "tsconfig.json",
            "eslint.config.mjs",
            "postcss.config.mjs",
            ".gitignore",
        ],
        infrastructure_files=[],
        database_files=[],
        documentation_files=["README.md"],
        readme=ReadmeSummary(
            path="README.md",
            title="Stock Price Prediction",
            headings=["Overview", "Architecture"],
            summary="A stock price prediction app with FastAPI and Next.js",
        ),
        warnings=[],
    )


# 1. Directory hierarchy formatting: preserves root dirs, root files, nested dirs, nested files
def test_directory_hierarchy_formatting_preserves_structure():
    profile = _load_stock_price_profile()
    tree_text, files, truncated = _format_directory_tree(
        profile.directory_tree,
        repository_name="stock-price-prediction",
        max_chars=16000,
    )

    assert "VERIFIED REPOSITORY DIRECTORY TREE (stock-price-prediction):" in tree_text
    assert "." in tree_text
    # Root level files present with brackets
    assert "package.json [package.json]" in tree_text
    assert "README.md [README.md]" in tree_text
    # Directories marked with trailing slash
    assert "backend/" in tree_text
    assert "src/" in tree_text
    # Nested directories and files preserved
    assert "app/" in tree_text
    assert "routers/" in tree_text
    assert "services/" in tree_text
    # Exact paths preserved in bracketed notations
    assert "[backend/app/main.py]" in tree_text or "[package.json]" in tree_text
    assert isinstance(truncated, bool)
    assert len(files) > 0


# 2. Root-level file filtering: returns only files directly at root (depth == 0)
def test_root_level_file_filtering_exact_depth_zero():
    profile = _load_stock_price_profile()
    root_files = _get_root_level_files(profile)

    assert "package.json" in root_files
    assert "README.md" in root_files
    assert "next.config.ts" in root_files
    assert "tsconfig.json" in root_files
    assert "eslint.config.mjs" in root_files
    assert "postcss.config.mjs" in root_files

    # Depth-0 rule: No slashes permitted in root files
    for rf in root_files:
        assert "/" not in rf, f"Found nested file in root-level list: {rf}"


# 3. Nested-file exclusion from root-level results
def test_nested_files_strictly_excluded_from_root_level():
    profile = _load_stock_price_profile()
    root_files = _get_root_level_files(profile)

    forbidden_nested_files = [
        "src/app/globals.css",
        "src/app/layout.tsx",
        "backend/app/main.py",
        "backend/requirements.txt",
        "src/components/theme-provider.tsx",
    ]
    for fn in forbidden_nested_files:
        assert fn not in root_files, f"Nested file {fn} was incorrectly included in root files!"


# 4. Duplicate path elimination: deterministic and deduplicated
def test_duplicate_path_elimination_in_tree_and_root_files():
    profile = _load_stock_price_profile()
    _, tree_files, _ = _format_directory_tree(
        profile.directory_tree,
        repository_name="stock-price-prediction",
    )
    assert len(tree_files) == len(set(tree_files)), (
        "Directory tree output contains duplicate file paths!"
    )

    root_files = _get_root_level_files(profile)
    assert len(root_files) == len(set(root_files)), (
        "Root-level file list contains duplicate paths!"
    )


# 5. Directory existence validation: detects existing directories
def test_directory_existence_validation_for_existing_directories():
    profile = _load_stock_price_profile()
    all_nodes = _collect_all_directory_nodes(profile.directory_tree)

    services_node = _find_directory_node("services", all_nodes)
    assert services_node is not None
    assert "services" in getattr(services_node, "path", "")

    components_node = _find_directory_node("components", all_nodes)
    assert components_node is not None
    assert "components" in getattr(components_node, "path", "")

    routers_node = _find_directory_node("backend routers", all_nodes)
    assert routers_node is not None
    assert "routers" in getattr(routers_node, "path", "")

    schemas_node = _find_directory_node("schemas", all_nodes)
    assert schemas_node is not None
    assert "schemas" in getattr(schemas_node, "path", "")


# 6. Nonexistent directory handling: screens folder not found + actual layout explanation
def test_nonexistent_directory_handling_screens_folder():
    profile = _load_stock_price_profile()
    all_nodes = _collect_all_directory_nodes(profile.directory_tree)

    screens_node = _find_directory_node("screens", all_nodes)
    assert screens_node is None, "screens folder should NOT exist in stock-price-prediction!"

    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.llm_service = MagicMock()

    res = rag.ask(
        repository_name="stock-price-prediction",
        question="Explain the purpose of the screens folder.",
    )

    assert res["context_used"] == 0
    assert res["sources"] == []
    expected_status = _directory_profile_status(profile)
    assert res["profile_evidence_status"] == expected_status
    if expected_status == "complete_snapshot":
        assert "does not contain a `screens/` directory" in res["answer"]
        assert "freshness" in res["answer"]
    else:
        assert "can't determine whether screens/ exists" in res["answer"]
        assert "not proof of absence" in res["answer"]
    assert "screens/" not in res["profile_evidence"]
    rag.llm_service.generate_answer.assert_not_called()


def test_missing_folder_in_incomplete_profile_is_not_proven_absent():
    profile = _load_stock_price_profile()
    profile.file_statistics.skipped_files = 2
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.list_indexed_files.return_value = ["README.md"]
    rag.llm_service = MagicMock()

    result = rag.ask("IncompleteRepo", "Explain the purpose of the screens folder.")

    assert "can't determine" in result["answer"]
    assert "not proof of absence" in result["answer"]
    assert result["profile_evidence_status"] == "incomplete_snapshot"
    assert result["sources"] == []
    rag.search_service.search.assert_not_called()
    rag.llm_service.generate_answer.assert_not_called()


def test_missing_folder_without_profile_is_unavailable_not_absent():
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = None
    rag.search_service = MagicMock()
    rag.llm_service = MagicMock()

    result = rag.ask("UnknownRepo", "Explain the purpose of the screens folder.")

    assert "can't determine" in result["answer"]
    assert "no usable indexed directory profile" in result["answer"]
    assert result["profile_evidence_status"] == "unavailable"
    assert result["sources"] == []
    rag.search_service.search.assert_not_called()
    rag.llm_service.generate_answer.assert_not_called()


def _missing_file_profile(skipped_files: int = 0):
    return SimpleNamespace(
        repository_id="owner/repository",
        repository_name="repository",
        directory_tree=SimpleNamespace(
            name=".",
            path=".",
            files=["README.md"],
            subdirectories=[],
            omitted_file_count=0,
            truncated=False,
        ),
        file_statistics=SimpleNamespace(skipped_files=skipped_files),
    )


@pytest.mark.parametrize(
    "question",
    [
        "Does the indexed repository contain backend/app/routers/auth.py? Given the profile "
        "completeness status, what can be concluded about absence?",
        "Where is backend/app/services/payments.py implemented, and what does it do?",
    ],
    ids=["NU-01", "NU-03"],
)
def test_unresolved_file_in_incomplete_profile_is_qualified(question):
    profile = _missing_file_profile(skipped_files=2)
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.list_indexed_files.return_value = ["README.md"]
    rag.llm_service = MagicMock()

    result = rag.ask("owner/repository", question)

    assert "not listed in the indexed manifest" in result["answer"]
    assert "incomplete" in result["answer"]
    assert "repository-wide absence cannot be established" in result["answer"]
    assert result["context_used"] == 0
    assert result["sources"] == []
    rag.llm_service.generate_answer.assert_not_called()


def test_unresolved_file_in_complete_profile_is_snapshot_scoped():
    profile = _missing_file_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.list_indexed_files.return_value = ["README.md"]
    rag.llm_service = MagicMock()

    result = rag.ask("owner/repository", "Explain backend/app/routers/auth.py")

    assert "stored directory-profile snapshot does not list" in result["answer"]
    assert "freshness against the current repository has not been checked" in result["answer"]
    assert "does not exist" not in result["answer"]
    assert result["context_used"] == 0
    assert result["sources"] == []


def test_unresolved_file_without_profile_is_distinct_from_incomplete_profile():
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = None
    rag.search_service = MagicMock()
    rag.search_service.list_indexed_files.return_value = ["README.md"]
    rag.llm_service = MagicMock()

    result = rag.ask("owner/repository", "Explain backend/app/routers/auth.py")

    assert "No usable directory profile is available" in result["answer"]
    assert "existence or absence cannot be determined" in result["answer"]
    assert "incomplete" not in result["answer"]
    assert result["context_used"] == 0
    assert result["sources"] == []


def test_existing_folder_without_code_chunks_uses_profile_evidence_only():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.retrieve_by_files_payload.return_value = {
        "documents": [[]],
        "metadatas": [[]],
    }
    rag.llm_service = MagicMock()

    result = rag.ask("ProfileOnlyFolderRepo", "What is in the src folder?")

    assert "confirms the src directory exists" in result["answer"]
    assert "No indexed source-code chunks" in result["answer"]
    assert result["profile_evidence_status"] == _directory_profile_status(profile)
    assert "src" in result["profile_evidence"]
    assert result["sources"] == []
    rag.llm_service.generate_answer.assert_not_called()


# 7. Folder-purpose retrieval using source evidence (services, components, routers)
def test_folder_purpose_retrieval_with_source_evidence():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.search_service = MagicMock()
    rag.search_service.retrieve_by_files_payload.return_value = {
        "documents": [[
            "def predict_price():\n    return 1",
            "def analyze_sentiment():\n    return 'positive'",
        ]],
        "metadatas": [[
            {
                "file_path": "backend/app/services/prediction_service.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "predict_price",
            },
            {
                "file_path": "backend/app/services/sentiment_service.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "analyze_sentiment",
            },
        ]],
    }
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "The `services` folder contains backend business logic modules. "
        "The function `predict_price` handles machine learning stock forecasts "
        "[backend/app/services/prediction_service.py:L1-L2]. The function "
        "`analyze_sentiment` handles sentiment analysis "
        "[backend/app/services/sentiment_service.py:L1-L2]."
    )

    res = rag.ask(
        repository_name="stock-price-prediction",
        question="What is the purpose of the services folder?",
    )

    assert res["context_used"] > 0
    assert any("services" in s["file_path"] for s in res["sources"])
    assert "prediction_service.py" in res["answer"]


def test_folder_purpose_invalid_citation_does_not_return_unverified_sources():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.retrieve_by_files_payload.return_value = {
        "documents": [["def predict_price(): ..."]],
        "metadatas": [[
            {
                "file_path": "backend/app/services/prediction_service.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "predict_price",
            }
        ]],
    }
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "The folder calculates forecasts "
        "[backend/app/services/ghost_service.py:L1-L5]."
    )

    result = rag.ask(
        repository_name="stock-price-prediction",
        question="What is the purpose of the services folder?",
    )

    assert result["sources"] == []
    assert "ghost_service.py" not in result["answer"]
    assert result["answer"] == (
        "Unable to verify the cited references against the supplied repository context."
    )


# 8. Overall architecture evidence completeness: Backend + Frontend + Integration
def test_overall_architecture_evidence_and_classification():
    qc = QuestionClassifier()
    aqc = ArchitectureQueryClassifier()

    q = "Explain the overall architecture of this repository."
    intent = qc.classify(q)
    assert intent == "architecture"

    arch_res = aqc.classify(q)
    assert arch_res.primary_intent == ArchitectureIntent.ARCHITECTURE_OVERVIEW

    prompt_svc = PromptService()
    prompt = prompt_svc.build_project_analysis_prompt(
        context="FastAPI backend and Next.js frontend source evidence",
        question=q,
        intent=intent,
        repository_name="stock-price-prediction",
    )
    # Must instruct systematic coverage of Backend, Frontend, and Integration
    assert "Backend Architecture" in prompt
    assert "Frontend Architecture" in prompt
    assert "Integration & Data Flow" in prompt
    assert "Never emit `undefined`" in prompt or "undefined" in prompt


# 9. Removal of undefined artifacts: cleans undefined, raw nulls, malformed fragments
def test_removal_of_undefined_and_malformed_artifacts():
    dirty_answer = (
        "Here is the architecture overview:\n\n"
        "### Backend Services\n"
        "undefined\n"
        "The system uses FastAPI with `main.py`.\n\n"
        "### Database\n"
        "null\n"
        "Database is not configured.\n\n"
        "```python\n"
        "def test():\n"
        "    pass\n"
        "# unclosed fence"
    )

    cleaned = _clean_answer_artifacts(dirty_answer)

    assert "undefined" not in cleaned
    assert "\nnull\n" not in cleaned
    assert "null" not in cleaned
    assert cleaned.endswith("```"), "Unclosed code fence should be automatically closed"


# 10. Authentication provider evidence validation: rejects NextAuth/Firebase without evidence
def test_auth_flow_extractor_requires_true_implementation_evidence():
    from app.services.architecture.auth_flow_extractor import AuthFlowExtractor

    extractor = AuthFlowExtractor()
    # A generic file with a loose 'providers:' or 'useAuth' but no NextAuth implementation
    generic_code = """
    export const useAuth = () => {
        // Just a placeholder hook with no actual provider or tokens
        return { user: null, isAuthenticated: false };
    };
    """
    providers, _, _, _, _, _ = extractor.extract(
        files={"src/hooks/useAuth.ts": generic_code},
        endpoints=[],
    )
    # Must NOT classify this as NextAuth
    assert not any(p.provider_type.value.lower() == "nextauth" for p in providers)


# 11. Unsupported authentication implementation handling: explicit unverified statement
def test_unsupported_auth_implementation_handling_in_prompt_and_rag():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "The available indexed source files do not establish an authentication implementation. "
        "A `useAuth` hook is referenced in frontend components, but its underlying implementation, "
        "session provider, or backend token verification has not been verified."
    )

    res = rag.ask(
        repository_name="stock-price-prediction",
        question="How does authentication work across the application?",
    )

    assert "does not establish an authentication implementation" in res["answer"]
    assert "NextAuth" not in res["answer"]
    assert "Firebase" not in res["answer"]


def test_auth_like_filename_without_implementation_does_not_prove_auth():
    profile = _load_stock_price_profile()
    profile.directory_tree.files.append("auth.py")
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "documents": [["# auth.py\nclass AuthService: pass"]],
        "metadatas": [[{"file_path": "auth.py", "language": "python"}]],
        "ids": [["auth-placeholder"]],
        "distances": [[0.1]],
    }
    rag.llm_service = MagicMock()

    result = rag.ask(
        repository_name="stock-price-prediction",
        question="How does authentication work across the application?",
    )

    assert "does not establish an authentication implementation" in result["answer"]
    rag.llm_service.generate_answer.assert_not_called()


def test_auth_implementation_in_nonstandard_file_is_retrieved_as_evidence():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile
    auth_doc = "def inspect_request(token):\n    return jwt.decode(token, signing_key)"
    payload = {
        "documents": [[auth_doc]],
        "metadatas": [[{"file_path": "middleware/identity.py", "language": "python"}]],
        "ids": [["identity-impl"]],
        "distances": [[0.1]],
    }
    rag.search_service = MagicMock()
    rag.search_service.search.return_value = payload
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "Request tokens are decoded in middleware/identity.py."
    )

    result = rag.ask(
        repository_name="stock-price-prediction",
        question="How does authentication work across the application?",
    )

    assert result["answer"]
    rag.llm_service.generate_answer.assert_called_once()
    assert "jwt.decode" in rag.llm_service.generate_answer.call_args.args[0]


# 12. Citation-to-source validation: strict citation verification against retrieved sources
def test_citation_to_source_strict_validation():
    packed = PackedContextResult(
        units=(
            PackedContextUnit(
                file_path="package.json",
                language="json",
                repository_id="stock-price-prediction",
                start_line=1,
                end_line=20,
                symbol_name="",
                chunk_type="file",
                content="{}",
                rank=1,
                chunk_index=0,
            ),
        ),
        formatted_context="File: package.json\n{}",
        context_used=1,
        sources=[{"file_path": "package.json", "language": "json"}],
        budget_chars=4000,
        used_chars=30,
        raw_chunk_count=1,
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )

    answer_with_hallucinated_citation = (
        "The project has [package.json:L1-L20] and also [nonexistent/deep/file.ts]."
    )

    verification = verify_citations(
        answer_with_hallucinated_citation,
        packed,
        repository_id="stock-price-prediction",
    )

    # package.json:L1-L20 should be valid, nonexistent/deep/file.ts should be invalid
    assert "[package.json:L1-L20]" in verification.valid_citations
    assert "[nonexistent/deep/file.ts]" in verification.invalid_citations


# 13. Repository switching and tenant isolation: different repository profiles do not bleed
def test_repository_switching_and_tenant_isolation():
    profile_a = _load_stock_price_profile()
    profile_b = RepositoryProfile(
        schema_version="1.0",
        repository_id="otheruser/other-repo",
        repository_name="other-repo",
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
        package_managers=["pip"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=2,
            directory_count=0,
            important_files=["requirements.txt"],
            files=["requirements.txt", "main.py"],
            omitted_file_count=0,
            subdirectories=[],
            truncated=False,
        ),
        file_statistics=FileStatistics(
            total_files=2,
            total_size_bytes=500,
            skipped_files=0,
            skipped_reasons={},
            by_category={"source": 1, "config": 1},
            by_extension={".py": 1, ".txt": 1},
        ),
        entry_points=[],
        configuration_files=["requirements.txt"],
        infrastructure_files=[],
        database_files=[],
        documentation_files=["README.md"],
        readme=ReadmeSummary(
            path="README.md",
            title="Other",
            headings=[],
            summary="Other repo",
        ),
        warnings=[],
    )

    root_files_a = _get_root_level_files(profile_a)
    root_files_b = _get_root_level_files(profile_b)

    assert "package.json" in root_files_a
    assert "package.json" not in root_files_b
    assert "requirements.txt" in root_files_b
    assert "requirements.txt" not in root_files_a


# 14. Existing directory-tree fast path: bypasses vector/BM25/Graph search
def test_directory_tree_fast_path_bypasses_vector_and_bm25():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.search_service = MagicMock()
    rag.llm_service = MagicMock()
    result = rag.ask(
        repository_name="stock-price-prediction",
        question="Explain the folder structure of this repository.",
    )

    # Search service should NOT be called for structure queries
    assert rag.search_service.search.call_count == 0
    assert result["sources"] == []
    assert "package.json" in result["profile_evidence"]
    assert result["profile_evidence_status"] == _directory_profile_status(profile)
    rag.llm_service.generate_answer.assert_not_called()


# 15. Existing general-code and Graph-RAG regression behavior: routes to hybrid search
def test_general_code_questions_use_hybrid_retrieval():
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "documents": [["def calculate_sma(prices): ..."]],
        "metadatas": [[{"file_path": "backend/app/utils/indicators.py", "language": "python"}]],
    }
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "The SMA calculation is in [backend/app/utils/indicators.py]."
    )

    res = rag.ask(
        repository_name="stock-price-prediction",
        question="How is the simple moving average calculated in the code?",
    )

    # General code question must trigger search service
    assert rag.search_service.search.call_count >= 1
    assert res["context_used"] > 0
