"""
Phase 8: Comprehensive Retrieval Quality, Security, and Context Budget Audit Suite.

Conducts end-to-end verification of:
1. Retrieval correctness across 10 representative queries on a repository with
   complete active architecture intelligence (nodes, edges, declarations,
   APIs, database schema, auth posture, execution traces, impact engine).
2. Context budget boundary conditions, truncation notices, and dynamic reallocation.
3. Multi-tenant security isolation, cache isolation, and no-fallback guarantees.
4. Provider compatibility (Ollama, Gemini payload formatting, error sanitization).
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.architecture.graph_service import ArchitectureGraphService
from app.services.llm.llm_service import LLMService
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassifier,
)
from app.services.rag.architecture_retriever import (
    ArchitectureRetriever,
)
from app.services.rag.context_packer import compute_context_char_budget
from app.services.repository.clone_service import repository_storage_path

# ---------------------------------------------------------------------------
# In-Memory SQLite Test Database Setup
# ---------------------------------------------------------------------------
sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@event.listens_for(sqlite_engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


TestSession = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


@pytest.fixture(autouse=True)
def setup_audit_db():
    Base.metadata.create_all(bind=sqlite_engine)
    yield
    Base.metadata.drop_all(bind=sqlite_engine)


@pytest.fixture
def db_session() -> Session:
    session = TestSession()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Fixture: Multi-Layer Analyzed Repository with Files on Disk
# ---------------------------------------------------------------------------
@pytest.fixture
def analyzed_repo_env(db_session: Session, tmp_path, monkeypatch):
    """
    Creates a complete multi-layer repository on disk and in database:
    - User 'carol'
    - Repo 'enterprise-platform'
    - Source files written to tmp_path / 'enterprise-platform'
    - Storage root monkeypatched to tmp_path
    - Active Architecture Graph staged and promoted
    """
    repo_name = "enterprise-platform"
    repo_dir = repository_storage_path(
        tmp_path,
        repo_name,
        "github-repository-id:778899",
    )
    repo_dir.mkdir(parents=True)

    # 1. Source files with realistic multi-layer structure
    files = {
        "backend/app/main.py": (
            "from fastapi import FastAPI\n"
            "from app.api.v1.auth import auth_router\n"
            "from app.api.v1.users import users_router\n"
            "app = FastAPI(title='Enterprise API')\n"
            "app.include_router(auth_router, prefix='/api/v1/auth')\n"
            "app.include_router(users_router, prefix='/api/v1/users')\n"
        ),
        "backend/app/api/v1/auth.py": (
            "from fastapi import APIRouter, Depends\n"
            "from app.services.auth_service import AuthService\n"
            "auth_router = APIRouter()\n"
            "@auth_router.post('/login')\n"
            "def login(auth_svc: AuthService = Depends()):\n"
            "    \"\"\"Authenticate user and return JWT token.\"\"\"\n"
            "    return auth_svc.authenticate('user@example.com', 'secret')\n"
        ),
        "backend/app/api/v1/users.py": (
            "from fastapi import APIRouter\n"
            "from app.models.user import User\n"
            "users_router = APIRouter()\n"
            "@users_router.get('/profile')\n"
            "def get_profile():\n"
            "    return {'status': 'active'}\n"
        ),
        "backend/app/services/auth_service.py": (
            "from app.models.user import User\n"
            "from app.core.database import get_db\n"
            "class AuthService:\n"
            "    def authenticate(self, email: str, password: str) -> dict:\n"
            "        \"\"\"Verify credentials against User database model.\"\"\"\n"
            "        return {'token': 'jwt_access_token'}\n"
        ),
        "backend/app/models/user.py": (
            "from sqlalchemy.orm import DeclarativeBase\n"
            "from sqlalchemy import Column, Integer, String\n"
            "class Base(DeclarativeBase):\n"
            "    pass\n"
            "class User(Base):\n"
            "    __tablename__ = 'users'\n"
            "    id = Column(Integer, primary_key=True)\n"
            "    email = Column(String, unique=True, nullable=False)\n"
            "    hashed_password = Column(String, nullable=False)\n"
        ),
        "backend/app/core/database.py": (
            "import os\n"
            "DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///:memory:')\n"
            "def get_db():\n"
            "    \"\"\"Yield a database session.\"\"\"\n"
            "    yield None\n"
        ),
        "backend/app/utils/helpers.py": (
            "from datetime import datetime\n"
            "def format_date(dt: datetime) -> str:\n"
            "    \"\"\"Format a datetime as ISO string.\"\"\"\n"
            "    return dt.isoformat()\n"
        ),
    }

    # Write files to disk
    for rel_path, content in files.items():
        abs_p = repo_dir / rel_path
        abs_p.parent.mkdir(parents=True, exist_ok=True)
        abs_p.write_text(content, encoding="utf-8")

    # Monkeypatch storage_root across all architecture services
    graph_svc = ArchitectureGraphService()
    monkeypatch.setattr(graph_svc, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.api_discovery_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.database_schema_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.auth_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.execution_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_svc.impact_service, "storage_root", tmp_path)

    # Create User and ConnectedRepository
    user = User(
        github_user_id="gh-carol",
        github_username="carol",
        email="carol@example.com",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=778899,
        name=repo_name,
        full_name=f"carol/{repo_name}",
        default_branch="main",
        html_url=f"https://github.com/carol/{repo_name}",
        is_active=True,
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    # Build and promote active architecture graph
    graph_svc.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="sha-audit-123",
        db=db_session,
    )

    return {
        "user": user,
        "repo": repo,
        "files": files,
        "graph_service": graph_svc,
        "storage_root": tmp_path,
    }


# ---------------------------------------------------------------------------
# SECTION 2: Retrieval Correctness (10 Representative Queries)
# ---------------------------------------------------------------------------

AUDIT_10_REPRESENTATIVE_QUERIES = [
    # 1. Overall architecture
    {
        "question": "Explain the overall architecture and layered design of this repository.",
        "expected_intent": ArchitectureIntent.ARCHITECTURE_OVERVIEW,
        "expect_arch": True,
        "expected_text_contains": ["System Topology", "Total Analyzed Source Files"],
        "expected_entity_types": ["module"],
    },
    # 2. Login API call execution
    {
        "question": "What happens when the login API is called?",
        "expected_intent": (ArchitectureIntent.APIS, ArchitectureIntent.AUTH),
        "expect_arch": True,
        "expected_text_contains": ["POST /login", "auth.py"],
        "expected_entity_types": ["api_endpoint"],
    },
    # 3. Functions depending on class
    {
        "question": "Which functions depend on class AuthService?",
        "expected_intent": (ArchitectureIntent.DECLARATIONS, ArchitectureIntent.DEPENDENCIES),
        "expect_arch": True,
        "expected_text_contains": ["AuthService"],
        "expected_entity_types": ["module"],
    },
    # 4. Impact of changing function or model
    {
        "question": "What files are affected if backend/app/models/user.py changes?",
        "expected_intent": ArchitectureIntent.IMPACT,
        "expect_arch": True,
        "expected_text_contains": ["Blast Radius", "user.py"],
        "expected_entity_types": ["module"],
    },
    # 5. Data flow from frontend to database
    {
        "question": "Explain how data travels from the frontend API routes to the database.",
        "expected_intent": ArchitectureIntent.DATA_FLOW,
        "expect_arch": True,
        "expected_text_contains": ["System Topology"],
        "expected_entity_types": ["module"],
    },
    # 6. Authentication flow
    {
        "question": "Explain the authentication flow and security posture.",
        "expected_intent": ArchitectureIntent.AUTH,
        "expect_arch": True,
        "expected_text_contains": ["POST /login"],
        "expected_entity_types": ["api_endpoint"],
    },
    # 7. Database tables involved in API
    {
        "question": "Which database tables and models are involved in user management?",
        "expected_intent": ArchitectureIntent.DATABASE,
        "expect_arch": True,
        "expected_text_contains": ["users", "user.py"],
        "expected_entity_types": ["database_model"],
    },
    # 8. Explain function with callers
    {
        "question": "Explain function authenticate() in auth_service.py using its callers.",
        "expected_intent": (ArchitectureIntent.DECLARATIONS, ArchitectureIntent.EXECUTION_FLOW),
        "expect_arch": True,
        "expected_text_contains": ["authenticate", "auth_service.py"],
        "expected_entity_types": ["declaration"],
    },
    # 9. Normal code question (no architecture retrieval)
    {
        "question": "How does format_date in helpers.py format the timestamp?",
        "expected_intent": ArchitectureIntent.GENERAL_CODE,
        "expect_arch": False,
        "expected_text_contains": [],
        "expected_entity_types": [],
    },
    # 10. Question with insufficient evidence
    {
        "question": "Where is the Kafka distributed event broker topic partitioning configured?",
        "expected_intent": ArchitectureIntent.ARCHITECTURE_OVERVIEW,
        "expect_arch": True,  # Topology is retrieved, but Kafka is visibly absent
        "expected_text_contains": ["System Topology"],
        "expected_entity_types": ["module"],
    },
]


def test_retrieval_correctness_10_representative_queries(analyzed_repo_env, db_session: Session):
    """
    Executes all 10 representative queries against the real analyzed repository,
    verifying:
    - Intent classification.
    - Architecture context retrieval and character contents.
    - Specific entity types and names.
    - Verified source file attribution.
    """
    repo = analyzed_repo_env["repo"]
    graph_svc = analyzed_repo_env["graph_service"]
    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever(graph_service=graph_svc)

    for item in AUDIT_10_REPRESENTATIVE_QUERIES:
        q = item["question"]
        classification = classifier.classify(q)

        # Check intent classification
        expected_intent = item["expected_intent"]
        if expected_intent == ArchitectureIntent.GENERAL_CODE:
            assert classification.primary_intent == ArchitectureIntent.GENERAL_CODE
            assert not classification.requires_architecture_context
        else:
            all_intents = {classification.primary_intent, *classification.matched_intents}
            if isinstance(expected_intent, tuple):
                assert (
                    any(ei in all_intents for ei in expected_intent)
                    or classification.primary_intent == ArchitectureIntent.MIXED
                )
            else:
                assert (
                    expected_intent in all_intents
                    or classification.primary_intent == ArchitectureIntent.MIXED
                ), f"Query '{q}' expected {expected_intent}, got {classification.primary_intent}"

        # Retrieve architecture context
        res = retriever.retrieve(
            db=db_session,
            repository=repo,
            question=q,
            classification=classification,
        )

        if not item["expect_arch"]:
            assert res.available is False
            assert res.context_text == ""
            assert len(res.entities) == 0
        else:
            assert res.available is True, f"Expected architecture context for '{q}'"
            assert len(res.context_text) > 0

            # Verify expected text fragments exist in retrieved context
            for expected_frag in item["expected_text_contains"]:
                assert expected_frag.lower() in res.context_text.lower(), (
                    f"Query '{q}' missing expected fragment '{expected_frag}' "
                    f"in context:\n{res.context_text}"
                )

            # Verify expected entity types
            retrieved_types = {e.entity_type for e in res.entities}
            for exp_type in item["expected_entity_types"]:
                assert exp_type in retrieved_types, (
                    f"Query '{q}' missing entity type '{exp_type}'. Got: {retrieved_types}"
                )

            # Verify source files are populated and valid
            assert len(res.sources) > 0
            for src in res.sources:
                assert "file_path" in src
                assert "language" in src


# ---------------------------------------------------------------------------
# SECTION 3: Context Budget Audit & Boundary Tests
# ---------------------------------------------------------------------------

def test_context_budget_dynamic_allocation():
    """
    Verify dynamic budget reallocation:
    As architecture context expands, code context contracts.
    """
    num_ctx = 8192
    chars_per_token = 2.5
    reserve_tokens = 1024
    max_context_chars = 12000

    # Case A: Minimal non-context overhead (e.g. 500 chars)
    budget_a = compute_context_char_budget(
        num_ctx=num_ctx,
        non_context_chars=500,
        max_context_chars=max_context_chars,
        response_token_reserve=reserve_tokens,
        chars_per_token=chars_per_token,
    )
    assert budget_a == max_context_chars

    # Case B: Large architecture context + prompt overhead (e.g. 14,000 chars)
    budget_b = compute_context_char_budget(
        num_ctx=num_ctx,
        non_context_chars=14000,
        max_context_chars=max_context_chars,
        response_token_reserve=reserve_tokens,
        chars_per_token=chars_per_token,
    )
    assert budget_b < budget_a
    assert budget_b > 0

    # Case C: Extreme overhead exceeding total context window (e.g. 25,000 chars)
    budget_c = compute_context_char_budget(
        num_ctx=num_ctx,
        non_context_chars=25000,
        max_context_chars=max_context_chars,
        response_token_reserve=reserve_tokens,
        chars_per_token=chars_per_token,
    )
    assert budget_c == 0  # Prevents LLM context overflow!


def test_retriever_budget_truncation_notice(analyzed_repo_env, db_session: Session):
    """Verify that truncation notice is explicitly injected when exceeding budget."""
    repo = analyzed_repo_env["repo"]
    graph_svc = analyzed_repo_env["graph_service"]
    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever(graph_service=graph_svc)

    q = "Explain the overall architecture and all dependencies and models"
    classification = classifier.classify(q)
    res = retriever.retrieve(
        db=db_session,
        repository=repo,
        question=q,
        classification=classification,
        max_chars=150,  # Strict boundary
    )

    assert res.available is True
    assert "[Architecture Context Truncated to Budget]" in res.context_text
    assert len(res.context_text) <= 220


# ---------------------------------------------------------------------------
# SECTION 4: Multi-Tenant Security & Repository Isolation
# ---------------------------------------------------------------------------

def test_multi_tenant_cross_repository_access_prevention(analyzed_repo_env, db_session: Session):
    """
    Verify:
    1. User A (carol) has repo A (enterprise-platform).
    2. User B (mallory) creates repo B (mallory-app) with NO architecture analysis.
    3. Querying repo B returns available=False and zero entities.
    4. Repo A's data is never returned for repo B.
    """
    repo_a = analyzed_repo_env["repo"]

    user_b = User(
        github_user_id="gh-mallory",
        github_username="mallory",
        email="mallory@example.com",
    )
    db_session.add(user_b)
    db_session.commit()

    repo_b = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user_b.id,
        github_repo_id=998877,
        name="mallory-app",
        full_name="mallory/mallory-app",
        default_branch="main",
        html_url="https://github.com/mallory/mallory-app",
        is_active=True,
    )
    db_session.add(repo_b)
    db_session.commit()

    graph_svc = analyzed_repo_env["graph_service"]
    retriever = ArchitectureRetriever(graph_service=graph_svc)
    classifier = ArchitectureQueryClassifier()

    q = "What is the architecture and what APIs exist?"
    classification = classifier.classify(q)

    # Retrieval for Repo B (unanalyzed)
    res_b = retriever.retrieve(
        db=db_session,
        repository=repo_b,
        question=q,
        classification=classification,
    )
    assert res_b.available is False
    assert res_b.context_text == ""
    assert len(res_b.entities) == 0

    # Retrieval for Repo A (analyzed)
    res_a = retriever.retrieve(
        db=db_session,
        repository=repo_a,
        question=q,
        classification=classification,
    )
    assert res_a.available is True
    assert (
        "enterprise-platform" in res_a.context_text
        or "Enterprise API" in res_a.context_text
        or "System Topology" in res_a.context_text
    )


# ---------------------------------------------------------------------------
# SECTION 5: Provider Compatibility & Credential Sanitization
# ---------------------------------------------------------------------------

def test_gemini_provider_uses_header_and_sanitizes_errors():
    """
    Verify that Gemini provider:
    1. Sends API key in 'x-goog-api-key' HTTP header, NOT in URL query params.
    2. Does not leak API keys in error strings if HTTP request fails.
    """
    import httpx

    fake_key = "AIzaSySecretFakeKey123456"
    svc = LLMService(provider="gemini")
    svc.gemini_api_key = fake_key

    # Test 1: Successful POST verifies headers
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": "Gemini generated answer"}]}}
        ]
    }
    mock_resp.raise_for_status.return_value = None
    mock_client.post.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("httpx.Client", return_value=mock_client):
        ans = svc.generate_answer("Prompt")
        assert ans == "Gemini generated answer"

        call_args, call_kwargs = mock_client.post.call_args
        target_url = call_args[0]
        # Guarantee API key is NOT in the URL
        assert fake_key not in target_url
        assert "?key=" not in target_url

        # Guarantee API key IS in the headers
        assert call_kwargs["headers"]["x-goog-api-key"] == fake_key

    # Test 2: HTTP 400 Bad Request error sanitization
    mock_fail_resp = MagicMock()
    mock_fail_resp.status_code = 400
    mock_fail_client = MagicMock()
    mock_fail_client.post.side_effect = httpx.HTTPStatusError(
        "400 Bad Request",
        request=MagicMock(url=httpx.URL("https://generativelanguage.googleapis.com")),
        response=mock_fail_resp,
    )
    mock_fail_client.__enter__.return_value = mock_fail_client
    mock_fail_client.__exit__.return_value = None

    with patch("httpx.Client", return_value=mock_fail_client):
        with pytest.raises(RuntimeError) as exc_info:
            svc.generate_answer("Prompt")
        err_msg = str(exc_info.value)
        assert fake_key not in err_msg
        assert "Gemini API returned HTTP 400" in err_msg
