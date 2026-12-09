from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException, status
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.chat import chat
from app.core.config import settings
from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.chat import ChatRequest
from app.schemas.repo_profile import DirectoryNode, FileStatistics, ReadmeSummary, RepositoryProfile
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassifier,
)
from app.services.rag.question_classifier import QuestionClassifier
from app.services.rag.rag_service import (
    RAGService,
    _format_directory_tree,
)


def _make_sample_directory_tree() -> DirectoryNode:
    return DirectoryNode(
        name=".",
        path=".",
        file_count=5,
        directory_count=2,
        important_files=["package.json", "README.md"],
        files=["package.json", "README.md", ".gitignore"],
        omitted_file_count=0,
        subdirectories=[
            DirectoryNode(
                name="src",
                path="src",
                file_count=2,
                directory_count=0,
                important_files=["src/index.ts"],
                files=["src/index.ts", "src/utils.ts"],
                omitted_file_count=0,
                subdirectories=[],
                truncated=False,
            ),
            DirectoryNode(
                name="docs",
                path="docs",
                file_count=0,
                directory_count=0,
                important_files=[],
                files=[],
                omitted_file_count=0,
                subdirectories=[],
                truncated=False,
            ),
        ],
        truncated=False,
    )


def _make_sample_profile(repo_name: str = "TestRepo") -> RepositoryProfile:
    return RepositoryProfile(
        schema_version="1.0",
        repository_id=f"testuser/{repo_name}",
        repository_name=repo_name,
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
        package_managers=["npm"],
        directory_tree=_make_sample_directory_tree(),
        file_statistics=FileStatistics(
            total_files=5,
            total_size_bytes=1024,
            skipped_files=0,
            skipped_reasons={},
            by_category={"source": 2, "config": 3},
            by_extension={".ts": 2, ".json": 1, ".md": 1, "": 1},
        ),
        entry_points=[],
        configuration_files=["package.json", ".gitignore"],
        infrastructure_files=[],
        database_files=[],
        documentation_files=["README.md"],
        readme=ReadmeSummary(path="README.md", title="Test", headings=[], summary="Summary"),
        warnings=[],
    )


# 1. Folder structure intent classification
def test_folder_structure_intent_classification():
    qc = QuestionClassifier()
    aqc = ArchitectureQueryClassifier()

    q = "Explain the folder structure of this repository."
    assert qc.classify(q) == "repository"

    arch_res = aqc.classify(q)
    assert arch_res.primary_intent == ArchitectureIntent.ARCHITECTURE_OVERVIEW


# 2. Directory structure intent classification
def test_directory_structure_intent_classification():
    qc = QuestionClassifier()
    aqc = ArchitectureQueryClassifier()

    q = "What is the directory structure?"
    assert qc.classify(q) == "repository"

    arch_res = aqc.classify(q)
    assert arch_res.primary_intent == ArchitectureIntent.ARCHITECTURE_OVERVIEW


# 3. File structure intent classification
def test_file_structure_intent_classification():
    qc = QuestionClassifier()
    q = "Explain the file structure of this project."
    assert qc.classify(q) == "repository"


# 4. Repository layout intent classification
def test_repository_layout_intent_classification():
    qc = QuestionClassifier()
    q = "Show me the repository layout."
    assert qc.classify(q) == "repository"


# 5. Correct retrieval from RepositoryProfile.directory_tree
def test_correct_retrieval_from_directory_tree():
    profile = _make_sample_profile("QuickGigApp")
    tree_text, files, truncated = _format_directory_tree(
        profile.directory_tree,
        repository_name="QuickGigApp",
    )

    assert "VERIFIED REPOSITORY DIRECTORY TREE (QuickGigApp):" in tree_text
    assert "package.json [package.json]" in tree_text
    assert "src/ (2 files)" in tree_text
    assert "index.ts [src/index.ts]" in tree_text
    assert "utils.ts [src/utils.ts]" in tree_text
    assert "docs/" in tree_text
    assert not truncated
    assert "package.json" in files
    assert "src/index.ts" in files


# 6. Dense vector search bypass for valid directory-tree queries
def test_dense_vector_search_bypass_for_structure_query():
    rag = RAGService()
    profile = _make_sample_profile("BypassRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {"documents": [[]], "metadatas": [[]]}

    rag.llm_service = MagicMock()
    result = rag.ask(
        repository_name="BypassRepo",
        question="Explain the folder structure of this repository.",
    )

    # Search service must NEVER be called
    assert rag.search_service.search.call_count == 0
    assert result["context_used"] > 0
    assert result["sources"] == []
    assert "package.json" in result["profile_evidence"]
    assert result["profile_evidence_status"] == "complete_snapshot"
    rag.llm_service.generate_answer.assert_not_called()


# 7. BM25 bypass for valid directory-tree queries
def test_bm25_bypass_for_structure_query():
    rag = RAGService()
    profile = _make_sample_profile("BM25BypassRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    mock_bm25 = MagicMock()
    rag.search_service.bm25_service = mock_bm25

    rag.llm_service = MagicMock()
    result = rag.ask(
        repository_name="BM25BypassRepo",
        question="What is the directory structure?",
    )

    # BM25 must NOT be invoked
    assert mock_bm25.search.call_count == 0
    assert result["sources"] == []
    assert "package.json" in result["profile_evidence"]
    rag.llm_service.generate_answer.assert_not_called()


# 8. Graph traversal bypass for dedicated structure queries
def test_graph_traversal_bypass_for_structure_query():
    rag = RAGService()
    profile = _make_sample_profile("GraphBypassRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.architecture_retriever = MagicMock()
    rag.llm_service = MagicMock()

    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    session = TestingSession()

    try:
        owner = User(
            id=uuid.uuid4(),
            github_user_id="user-graph-bypass",
            github_username="test",
            email="test@example.com",
        )
        session.add(owner)
        session.commit()

        repo = ConnectedRepository(
            id=uuid.uuid4(),
            user_id=owner.id,
            github_repo_id=88001,
            name="GraphBypassRepo",
            full_name="test/GraphBypassRepo",
            is_private=False,
            html_url="https://github.com/test/GraphBypassRepo",
            is_active=True,
            status="ready",
        )
        session.add(repo)
        session.commit()

        with patch.object(settings, "ARCHITECTURE_RAG_ENABLED", True):
            result = rag.ask(
                repository_name="GraphBypassRepo",
                question="Explain the folder structure of this repository.",
                connected_repo=repo,
                authenticated_user_id=owner.id,
                db=session,
            )

        # Architecture graph retriever must NOT be executed for dedicated structure query
        assert rag.architecture_retriever.retrieve.call_count == 0
        assert result["architecture_context_used"] is False
        assert result["sources"] == []
        rag.llm_service.generate_answer.assert_not_called()
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


# 9. Graceful fallback when directory_tree is missing
def test_graceful_fallback_when_directory_tree_missing():
    rag = RAGService()

    # Profile with invalid/empty directory tree
    empty_profile = _make_sample_profile("FallbackRepo")
    empty_profile.directory_tree = DirectoryNode(
        name=".", path=".", file_count=0, directory_count=0, files=[], subdirectories=[]
    )

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = empty_profile

    # Normal search mock
    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "documents": [["Fallback content in file"]],
        "metadatas": [[{"file_path": "fallback.py", "start_line": 1, "end_line": 10}]],
    }

    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Fallback answer."

    result = rag.ask(
        repository_name="FallbackRepo",
        question="Explain the folder structure of this repository.",
    )

    # Since tree was empty, normal search MUST be invoked as graceful fallback
    assert rag.search_service.search.call_count >= 1
    assert result["answer"] == "Fallback answer."


# 10. No fabricated paths in generated context
def test_no_fabricated_paths_in_generated_context():
    rag = RAGService()
    profile = _make_sample_profile("FabricationCheckRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.llm_service = MagicMock()

    result = rag.ask(
        repository_name="FabricationCheckRepo",
        question="Explain the folder structure of this repository.",
    )

    # Verified paths are exposed as profile evidence, never source citations.
    assert "package.json" in result["profile_evidence"]
    assert "src/index.ts" in result["profile_evidence"]
    assert "src/utils.ts" in result["profile_evidence"]

    # Fabricated / non-existent paths must NOT appear in the answer or evidence.
    assert "src/non_existent_file.py" not in result["answer"]
    assert "src/non_existent_file.py" not in result["profile_evidence"]
    assert "random_fake_folder/" not in result["answer"]
    assert result["sources"] == []
    rag.llm_service.generate_answer.assert_not_called()


# 11. Repository ownership and tenant isolation
def test_repository_ownership_and_tenant_isolation():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    session = TestingSession()

    try:
        owner = User(
            id=uuid.uuid4(),
            github_user_id="user-12345",
            github_username="owneruser",
            email="owner@example.com",
        )
        other_user = User(
            id=uuid.uuid4(),
            github_user_id="user-67890",
            github_username="otheruser",
            email="other@example.com",
        )
        session.add_all([owner, other_user])
        session.commit()

        repo = ConnectedRepository(
            id=uuid.uuid4(),
            user_id=owner.id,
            github_repo_id=99999,
            name="PrivateRepo",
            full_name="owneruser/PrivateRepo",
            is_private=True,
            html_url="https://github.com/owneruser/PrivateRepo",
            is_active=True,
            status="ready",
        )
        session.add(repo)
        session.commit()

        req = ChatRequest(
            repository_name="PrivateRepo",
            question="Explain the folder structure of this repository.",
        )

        with pytest.raises(HTTPException) as exc_info:
            coro = chat(req, user=other_user, db=session)
            try:
                coro.send(None)
            finally:
                coro.close()

        assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND
        assert "No active connected repository" in exc_info.value.detail
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)


# 12. Existing general-code questions still use normal hybrid retrieval
def test_existing_general_code_questions_use_normal_hybrid_retrieval():
    rag = RAGService()
    profile = _make_sample_profile("GeneralCodeRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "documents": [["def calculate_total(): pass"]],
        "metadatas": [[{"file_path": "src/utils.ts", "start_line": 1, "end_line": 5}]],
    }

    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Calculation function."

    rag.ask(
        repository_name="GeneralCodeRepo",
        question="How does calculate_total work?",
    )

    # General code question MUST invoke search_service
    assert rag.search_service.search.call_count >= 1


# 13. Existing architecture questions still use Graph-RAG
def test_existing_architecture_questions_still_use_graph_rag():
    rag = RAGService()
    profile = _make_sample_profile("ArchitectureRepo")

    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    rag.architecture_retriever = MagicMock()
    from app.schemas.chat import ArchitectureEntity
    from app.services.rag.architecture_retriever import ArchitectureContextResult

    rag.architecture_retriever.retrieve.return_value = ArchitectureContextResult(
        available=True,
        context_text="System Architecture: Microservices",
        entities=[ArchitectureEntity(entity_type="module", name="auth")],
        sources=[{"file_path": "auth.py", "language": "python"}],
    )

    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "documents": [["auth service logic"]],
        "metadatas": [[{"file_path": "auth.py", "start_line": 1, "end_line": 10}]],
    }

    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Architecture explanation."

    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    session = TestingSession()

    try:
        owner = User(
            id=uuid.uuid4(),
            github_user_id="user-arch-repo",
            github_username="test",
            email="test@example.com",
        )
        session.add(owner)
        session.commit()

        repo = ConnectedRepository(
            id=uuid.uuid4(),
            user_id=owner.id,
            github_repo_id=88002,
            name="ArchitectureRepo",
            full_name="test/ArchitectureRepo",
            is_private=False,
            html_url="https://github.com/test/ArchitectureRepo",
            is_active=True,
            status="ready",
        )
        session.add(repo)
        session.commit()

        with patch.object(settings, "ARCHITECTURE_RAG_ENABLED", True):
            result = rag.ask(
                repository_name="ArchitectureRepo",
                question="Explain the complete architecture and system design.",
                connected_repo=repo,
                authenticated_user_id=owner.id,
                db=session,
            )

        # Pure architecture question MUST execute architecture retriever
        assert rag.architecture_retriever.retrieve.call_count >= 1
        assert result["architecture_context_used"] is True
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()
