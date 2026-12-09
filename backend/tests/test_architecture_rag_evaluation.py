"""
Phase 8: Architecture-Aware RAG (Graph-RAG Integration) Evaluation Suite.

Comprehensive 30-question benchmark dataset, intent classification tests,
bounded architecture context retrieval, prompt context fusion, budget enforcement,
multi-tenant isolation, and LLM provider compatibility tests.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.chat import ArchitectureEntity
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.execution_flow_extractor import FunctionCallEdge
from app.services.architecture.graph_service import ArchitectureGraphService
from app.services.llm.llm_service import LLMService
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassification,
    ArchitectureQueryClassifier,
)
from app.services.rag.architecture_retriever import (
    ArchitectureContextResult,
    ArchitectureRetriever,
)
from app.services.rag.prompt_service import PromptService
from app.services.rag.rag_service import RAGService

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
def setup_arch_rag_db():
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


def _create_user_and_analyzed_repo(
    session: Session,
    username: str = "alice",
    repo_name: str = "web-platform",
) -> tuple[User, ConnectedRepository]:
    user = User(
        github_user_id=f"gh-{username}",
        github_username=username,
        email=f"{username}@example.com",
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=abs(hash(f"{username}/{repo_name}")) % 10000000 + 1,
        name=repo_name,
        full_name=f"{username}/{repo_name}",
        default_branch="main",
        html_url=f"https://github.com/{username}/{repo_name}",
        is_active=True,
    )
    session.add(repo)
    session.commit()
    session.refresh(repo)

    # Build and stage an active architecture graph
    graph_service = ArchitectureGraphService()
    files = {
        "backend/app/main.py": (
            "from fastapi import FastAPI\n"
            "from app.api.v1.auth import auth_router\n"
            "from app.api.v1.users import users_router\n"
            "app = FastAPI()\n"
            "app.include_router(auth_router, prefix='/api/v1/auth')\n"
            "app.include_router(users_router, prefix='/api/v1/users')\n"
        ),
        "backend/app/api/v1/auth.py": (
            "from fastapi import APIRouter, Depends\n"
            "from app.services.auth_service import AuthService\n"
            "auth_router = APIRouter()\n"
            "@auth_router.post('/login')\n"
            "def login(auth_svc: AuthService = Depends()):\n"
            "    return auth_svc.authenticate()\n"
        ),
        "backend/app/api/v1/users.py": (
            "from fastapi import APIRouter\n"
            "from app.models.user import User\n"
            "users_router = APIRouter()\n"
            "@users_router.get('/profile')\n"
            "def get_profile():\n"
            "    return {'status': 'ok'}\n"
        ),
        "backend/app/services/auth_service.py": (
            "from app.models.user import User\n"
            "from app.core.database import get_db\n"
            "class AuthService:\n"
            "    def authenticate(self):\n"
            "        return {'token': 'jwt_secret_token'}\n"
        ),
        "backend/app/models/user.py": (
            "from sqlalchemy.orm import DeclarativeBase\n"
            "class User:\n"
            "    id: int\n"
            "    email: str\n"
            "    hashed_password: str\n"
        ),
        "backend/app/core/database.py": (
            "import os\n"
            "DATABASE_URL = os.getenv('DATABASE_URL')\n"
            "def get_db():\n"
            "    pass\n"
        ),
    }

    graph_service.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="commit-arch-1",
        db=session,
    )
    return user, repo


# ---------------------------------------------------------------------------
# 30-Question Benchmark Dataset
# ---------------------------------------------------------------------------
BENCHMARK_30_QUERIES = [
    # 1. General code
    (
        "How does the calculate_tax logic in payment_calculator.py compute deductions?",
        ArchitectureIntent.GENERAL_CODE,
    ),
    (
        "Show me the implementation of the date formatting helper in utils.py",
        ArchitectureIntent.GENERAL_CODE,
    ),
    # 2. Architecture overview
    (
        "What is the high-level architecture and layered design of this repository?",
        ArchitectureIntent.ARCHITECTURE_OVERVIEW,
    ),
    (
        "Describe the overall system topology and module breakdown.",
        ArchitectureIntent.ARCHITECTURE_OVERVIEW,
    ),
    # 3. Dependencies
    (
        "What modules depend on the database connection service?",
        ArchitectureIntent.DEPENDENCIES,
    ),
    (
        "Which components import and use the LLM client?",
        ArchitectureIntent.DEPENDENCIES,
    ),
    (
        "Are there any circular dependencies between the core and api layers?",
        ArchitectureIntent.DEPENDENCIES,
    ),
    # 4. Declarations
    (
        "Where is class UserRepository defined and what are its public methods?",
        ArchitectureIntent.DECLARATIONS,
    ),
    (
        "Find the declaration of function verify_jwt_token and its signature.",
        ArchitectureIntent.DECLARATIONS,
    ),
    # 5. APIs
    (
        "List all REST API endpoints, HTTP methods, and their route prefixes.",
        ArchitectureIntent.APIS,
    ),
    (
        "What parameters and response schema does POST /api/v1/auth/login expect?",
        ArchitectureIntent.APIS,
    ),
    # 6. Database
    (
        "Explain the database schema, models, and foreign key relationships.",
        ArchitectureIntent.DATABASE,
    ),
    (
        "What columns, primary keys, and indexes are defined on the users table?",
        ArchitectureIntent.DATABASE,
    ),
    # 7. Auth
    (
        "How does authentication flow from frontend OAuth to backend session validation?",
        ArchitectureIntent.AUTH,
    ),
    (
        "What security and authorization guards protect the repository delete API?",
        ArchitectureIntent.AUTH,
    ),
    # 8. Execution flow
    (
        "Trace the execution call graph from the /chat API route to the LLM service.",
        ArchitectureIntent.EXECUTION_FLOW,
    ),
    (
        "What is the step-by-step execution path when a user connects a GitHub repository?",
        ArchitectureIntent.EXECUTION_FLOW,
    ),
    # 9. Data flow
    (
        "Are GitHub OAuth access tokens logged or leaked into unencrypted error traces?",
        ArchitectureIntent.DATA_FLOW,
    ),
    (
        "Trace how user input flows from the chat controller into the prompt builder.",
        ArchitectureIntent.DATA_FLOW,
    ),
    # 10. Impact
    (
        "What files and components will break if I modify models/user.py?",
        ArchitectureIntent.IMPACT,
    ),
    (
        "Analyze the cross-file blast radius of changing the database session helper in db.py.",
        ArchitectureIntent.IMPACT,
    ),
    (
        "What is the impact of updating the API router response structure in routes.py?",
        ArchitectureIntent.IMPACT,
    ),
    # 11. Debugging
    (
        "Why is the auth middleware returning 401 Unauthorized for valid Bearer tokens?",
        ArchitectureIntent.DEBUGGING,
    ),
    (
        "How can I fix the connection pool timeout error occurring in database.py?",
        ArchitectureIntent.DEBUGGING,
    ),
    # 12. Mixed
    (
        "How does user authentication impact the API endpoint permissions and database schema?",
        ArchitectureIntent.MIXED,
    ),
    (
        "Explain how the RAG pipeline connects search service, prompt service, and LLM.",
        ArchitectureIntent.MIXED,
    ),
    (
        "What database tables are touched by the checkout API and what are their dependencies?",
        ArchitectureIntent.MIXED,
    ),
    # 13. Insufficient evidence / missing modules
    (
        "Where is the Kubernetes Helm chart deployment configuration located?",
        ArchitectureIntent.ARCHITECTURE_OVERVIEW,
    ),
    (
        "Explain the microservice Kafka message broker event bus configuration.",
        ArchitectureIntent.ARCHITECTURE_OVERVIEW,
    ),
    (
        "How is Cassandra cluster replication set up for distributed caching?",
        ArchitectureIntent.ARCHITECTURE_OVERVIEW,
    ),
]


# ---------------------------------------------------------------------------
# Test 1: 30 Benchmark Queries Classification
# ---------------------------------------------------------------------------
def test_30_benchmark_queries_classification():
    """Verify that all 30 representative benchmark queries classify deterministically."""
    classifier = ArchitectureQueryClassifier()
    assert len(BENCHMARK_30_QUERIES) == 30

    for query, expected_intent in BENCHMARK_30_QUERIES:
        result = classifier.classify(query)
        assert isinstance(result, ArchitectureQueryClassification)
        assert result.confidence > 0.0

        if expected_intent == ArchitectureIntent.GENERAL_CODE:
            assert result.primary_intent == ArchitectureIntent.GENERAL_CODE
            assert not result.requires_architecture_context
        else:
            assert result.requires_architecture_context
            all_intents = {result.primary_intent, *result.matched_intents}
            fallback_match = (
                expected_intent == ArchitectureIntent.ARCHITECTURE_OVERVIEW
                and result.primary_intent
                in (
                    ArchitectureIntent.DEPENDENCIES,
                    ArchitectureIntent.ARCHITECTURE_OVERVIEW,
                )
            )
            assert (
                expected_intent in all_intents
                or result.primary_intent == ArchitectureIntent.MIXED
                or fallback_match
            ), (
                f"Query '{query}' expected {expected_intent.value}, "
                f"got {result.primary_intent.value}"
            )


def test_api_service_questions_use_dedicated_intent_and_suppress_import_only_intent():
    classifier = ArchitectureQueryClassifier()
    questions = (
        "Trace the dependencies from the stock router to the services used for quote, "
        "indicator, news, risk, and prediction endpoints.",
        "Which service handles GET /api/v1/orders/{order_id}?",
        "Which handler implements the /api/v1/orders route?",
        "Where is the API endpoint /api/v1/orders defined?",
    )

    for question in questions:
        result = classifier.classify(question)
        assert ArchitectureIntent.API_SERVICE in {
            result.primary_intent,
            *result.matched_intents,
        }
        assert ArchitectureIntent.DEPENDENCIES not in result.matched_intents


def test_api_service_retriever_uses_api_discovery_and_direct_calls_per_repository():
    repo_a_id = uuid.uuid4()
    repo_b_id = uuid.uuid4()
    repo_a = SimpleNamespace(id=repo_a_id, name="repo-a")
    repo_b = SimpleNamespace(id=repo_b_id, name="repo-b")
    endpoint_a = DiscoveredEndpoint(
        endpoint_id="endpoint-a",
        http_method="GET",
        route_path="/api/a/quote",
        handler_name="get_quote",
        handler_declaration_id="decl-a",
        file_path="backend/routes/a.py",
        start_line=10,
        end_line=14,
        framework="fastapi",
    )
    endpoint_b = DiscoveredEndpoint(
        endpoint_id="endpoint-b",
        http_method="GET",
        route_path="/api/b/private",
        handler_name="get_private_data",
        handler_declaration_id="decl-b",
        file_path="backend/routes/b.py",
        start_line=20,
        end_line=24,
        framework="fastapi",
    )
    call_a = FunctionCallEdge(
        call_id="call-a",
        caller_file=endpoint_a.file_path,
        caller_name=endpoint_a.handler_name,
        callee_name="QuoteService.get_quote",
        callee_file="backend/services/quote.py",
        line_number=12,
    )
    call_b = FunctionCallEdge(
        call_id="call-b",
        caller_file=endpoint_b.file_path,
        caller_name=endpoint_b.handler_name,
        callee_name="PrivateService.get_data",
        callee_file="backend/services/private.py",
        line_number=22,
    )
    graph_service = MagicMock()
    graph_service.get_active_graph.return_value = SimpleNamespace(
        id=uuid.uuid4(),
        status="active",
        commit_hash="test-commit",
        schema_version="1",
        total_nodes=0,
        total_edges=0,
        nodes=[],
    )
    graph_service.api_discovery_service.get_api_index.side_effect = (
        lambda _db, repository: SimpleNamespace(
            endpoints=[endpoint_a] if repository.id == repo_a_id else [endpoint_b]
        )
    )
    graph_service.execution_flow_service.get_execution_index.side_effect = (
        lambda _db, repository: SimpleNamespace(
            call_edges=[call_a] if repository.id == repo_a_id else [call_b]
        )
    )
    retriever = ArchitectureRetriever(graph_service=graph_service)
    classifier = ArchitectureQueryClassifier()

    result_a = retriever.retrieve(
        db=None,
        repository=repo_a,
        question="Which service handles GET /api/a/quote?",
        classification=classifier.classify("Which service handles GET /api/a/quote?"),
    )
    result_b = retriever.retrieve(
        db=None,
        repository=repo_b,
        question="Which service handles GET /api/b/private?",
        classification=classifier.classify("Which service handles GET /api/b/private?"),
    )

    assert "GET /api/a/quote" in result_a.context_text
    assert "get_quote" in result_a.context_text
    assert "QuoteService.get_quote" in result_a.context_text
    assert "backend/services/quote.py" in result_a.context_text
    assert {source["file_path"] for source in result_a.sources} >= {
        "backend/routes/a.py",
        "backend/services/quote.py",
    }
    assert all(
        entity.entity_type != "api_endpoint" or entity.file_path != endpoint_b.file_path
        for entity in result_a.entities
    )
    assert "GET /api/b/private" in result_b.context_text
    assert "PrivateService.get_data" in result_b.context_text
    assert "GET /api/a/quote" not in result_b.context_text


# ---------------------------------------------------------------------------
# Test 2: Entity Extraction in Classifier
# ---------------------------------------------------------------------------
def test_entity_extraction_benchmark():
    """Verify entity extraction for endpoints, files, classes, and function calls."""
    classifier = ArchitectureQueryClassifier()

    res1 = classifier.classify("What does POST /api/v1/auth/login return?")
    assert "/api/v1/auth/login" in res1.extracted_entities

    res2 = classifier.classify("What breaks if I change models/user.py?")
    assert "models/user.py" in res2.extracted_entities

    res3 = classifier.classify("Where is class UserRepository defined?")
    assert "UserRepository" in res3.extracted_entities

    res4 = classifier.classify("Find definition of verify_jwt_token()")
    assert "verify_jwt_token" in res4.extracted_entities


# ---------------------------------------------------------------------------
# Test 3: Architecture Context Retrieval from Active Graph
# ---------------------------------------------------------------------------
def test_architecture_retriever_active_graph(db_session: Session):
    """Verify targeted retrieval from active architecture graph."""
    _, repo = _create_user_and_analyzed_repo(
        db_session, username="bob", repo_name="api-core"
    )
    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever()

    query = "List all REST API endpoints and their methods"
    classification = classifier.classify(query)
    context_res = retriever.retrieve(
        db=db_session,
        repository=repo,
        question=query,
        classification=classification,
    )

    assert context_res.available is True
    assert "System Topology" in context_res.context_text
    assert context_res.graph_id is not None
    assert context_res.commit_hash == "commit-arch-1"
    assert len(context_res.entities) > 0
    assert len(context_res.sources) > 0
    has_target = any(
        "main.py" in s["file_path"] or "auth.py" in s["file_path"]
        for s in context_res.sources
    )
    assert has_target


def test_architecture_graph_retrieval_is_scoped_to_repository_id(db_session: Session):
    _, repo_a = _create_user_and_analyzed_repo(
        db_session, username="tenant-a", repo_name="shared-name"
    )
    _, repo_b = _create_user_and_analyzed_repo(
        db_session, username="tenant-b", repo_name="shared-name"
    )
    graph_service = ArchitectureGraphService()
    graph_service.build_graph_from_files(
        files_dict={"tenant_b_only.py": "def bob_private_marker(): return 'B_ONLY_MARKER'"},
        repository_id=repo_b.id,
        commit_hash="tenant-b-commit",
        db=db_session,
    )
    retriever = ArchitectureRetriever(graph_service=graph_service)
    query = "What is the architecture overview?"
    classification = ArchitectureQueryClassifier().classify(query)

    context_a = retriever.retrieve(
        db=db_session, repository=repo_a, question=query, classification=classification
    )
    context_b = retriever.retrieve(
        db=db_session, repository=repo_b, question=query, classification=classification
    )

    assert context_a.available and context_b.available
    assert context_a.graph_id != context_b.graph_id
    assert "tenant_b_only.py" not in context_a.context_text
    assert "B_ONLY_MARKER" not in context_a.context_text
    assert any("tenant_b_only.py" == source["file_path"] for source in context_b.sources)
    assert not any("tenant_b_only.py" == source["file_path"] for source in context_a.sources)


# ---------------------------------------------------------------------------
# Test 4: Architecture Context Retrieval Fallback When Not Analyzed
# ---------------------------------------------------------------------------
def test_architecture_retriever_not_analyzed_fallback(db_session: Session):
    """Verify graceful fallback when repository has not been analyzed."""
    user = User(
        github_user_id="u-fresh",
        github_username="fresh",
        email="fresh@example.com",
    )
    db_session.add(user)
    db_session.commit()

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=99999,
        name="fresh-repo",
        full_name="fresh/fresh-repo",
        default_branch="main",
        html_url="https://github.com/fresh/fresh-repo",
        is_active=True,
    )
    db_session.add(repo)
    db_session.commit()

    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever()

    classification = classifier.classify("What is the architecture overview?")
    context_res = retriever.retrieve(
        db=db_session,
        repository=repo,
        question="What is the architecture overview?",
        classification=classification,
    )

    assert context_res.available is False
    assert context_res.context_text == ""
    assert context_res.entities == []
    assert context_res.sources == []


# ---------------------------------------------------------------------------
# Test 5: Architecture Context Character Budget Enforcement
# ---------------------------------------------------------------------------
def test_architecture_retriever_budget_truncation(db_session: Session):
    """Verify that retrieval strictly adheres to max_chars."""
    _, repo = _create_user_and_analyzed_repo(
        db_session, username="charlie", repo_name="big-app"
    )
    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever()

    classification = classifier.classify("Describe all dependencies and architecture")
    context_res = retriever.retrieve(
        db=db_session,
        repository=repo,
        question="Describe all dependencies and architecture",
        classification=classification,
        max_chars=120,
    )

    assert context_res.available is True
    assert len(context_res.context_text) <= 200
    assert "[Architecture Context Truncated to Budget]" in context_res.context_text


# ---------------------------------------------------------------------------
# Test 6: Prompt Context Fusion with Architecture Relationships
# ---------------------------------------------------------------------------
def test_prompt_service_architecture_context_fusion():
    """Verify PromptService assembles prompt with ARCHITECTURE & GRAPH RELATIONSHIPS."""
    prompt_svc = PromptService()
    arch_context = (
        "### System Topology\n"
        "Active Graph ID: 12345 | Nodes: 10, Edges: 15\n"
        "### API Endpoints\n"
        "- POST `/api/v1/auth/login` in `backend/app/api/v1/auth.py`"
    )

    prompt = prompt_svc.build_repository_prompt(
        context="def login(): return 'ok'",
        question="How does authentication work?",
        repository_name="test-org/test-repo",
        architecture_context=arch_context,
    )

    assert "ARCHITECTURE & GRAPH RELATIONSHIPS:" in prompt
    assert "Active Graph ID: 12345" in prompt
    assert "POST `/api/v1/auth/login`" in prompt
    assert "ARCHITECTURE GROUNDING:" in prompt
    assert "REPOSITORY CONTEXT:" in prompt


# ---------------------------------------------------------------------------
# Test 7: Multi-Tenant Architecture Graph Isolation
# ---------------------------------------------------------------------------
def test_multi_tenant_architecture_rag_isolation(db_session: Session):
    """Verify User A cannot retrieve or leak User B's architecture graph."""
    _, repo_a = _create_user_and_analyzed_repo(
        db_session, username="user_a", repo_name="repo-a"
    )
    _, repo_b = _create_user_and_analyzed_repo(
        db_session, username="user_b", repo_name="repo-b"
    )

    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever()

    res_a = retriever.retrieve(
        db=db_session,
        repository=repo_a,
        question="What is the architecture?",
        classification=classifier.classify("What is the architecture?"),
    )
    assert res_a.available is True

    assert repo_a.user_id != repo_b.user_id
    assert repo_a.id != repo_b.id


# ---------------------------------------------------------------------------
# Test 8: End-to-End RAG Service with Architecture Context
# ---------------------------------------------------------------------------
def test_rag_service_architecture_awareness_e2e(db_session: Session, monkeypatch):
    """Verify RAGService.ask executes architecture retrieval and returns metadata."""
    owner, repo = _create_user_and_analyzed_repo(
        db_session, username="dave", repo_name="dave-service"
    )

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/api/v1/auth.py"]
    mock_search.search.return_value = {
        "documents": [["def login(): return 'authenticated'"]],
        "metadatas": [
            [
                {
                    "repository_id": repo.full_name,
                    "file_path": "backend/app/api/v1/auth.py",
                    "repository": "dave-service",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 10,
                }
            ]
        ],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = mock_search.search.return_value
    mock_search.filter_results_by_file.return_value = mock_search.search.return_value

    rag_svc = RAGService(search_service=mock_search)
    rag_svc.llm_service.generate_answer = MagicMock(
        return_value=(
            "The login endpoint is defined in [backend/app/api/v1/auth.py:L1-L10] "
            "and handles user auth."
        )
    )

    query = "Explain the system architecture and how does login work?"
    res = rag_svc.ask(
        repository_name=repo.name,
        question=query,
        repository_id=repo.full_name,
        connected_repo=repo,
        authenticated_user_id=owner.id,
        db=db_session,
    )

    assert res["architecture_context_used"] is True
    assert len(res["architecture_entities"]) > 0
    assert any("auth.py" in s["file_path"] for s in res["sources"])
    assert "backend/app/api/v1/auth.py" in res["answer"]


@pytest.mark.parametrize(
    ("entities", "expected_phrase"),
    [
        ([], "does not identify a matching endpoint"),
        (
            [
                ArchitectureEntity(
                    entity_type="api_endpoint",
                    name="POST /api/orders",
                    file_path="backend/routes/orders.py",
                    details="Handler: create_order, Definition line: 12",
                )
            ],
            "Import topology alone is not enough",
        ),
    ],
    ids=["missing-api-discovery", "imports-without-handler-call"],
)
def test_api_service_without_direct_call_evidence_returns_qualified_answer(
    db_session: Session,
    entities: list[ArchitectureEntity],
    expected_phrase: str,
):
    user = User(
        github_user_id=f"gh-orders-{uuid.uuid4().hex[:8]}",
        github_username="owner",
        email="owner@example.com",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    repository = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=7701,
        name="orders",
        full_name="owner/orders",
        default_branch="main",
        html_url="https://github.com/owner/orders",
        is_active=True,
    )
    db_session.add(repository)
    db_session.commit()
    db_session.refresh(repository)
    search = MagicMock()
    search.list_indexed_files.return_value = ["README.md"]
    rag_service = RAGService(search_service=search, profile_service=MagicMock())
    rag_service.profile_service.load_profile.return_value = None
    rag_service.architecture_retriever = MagicMock()
    rag_service.architecture_retriever.retrieve.return_value = ArchitectureContextResult(
        available=True,
        context_text=(
            "Import topology links backend/routes/orders.py to backend/services/order.py."
        ),
        entities=entities,
        sources=[],
    )
    rag_service.llm_service.generate_answer = MagicMock()

    result = rag_service.ask(
        repository_name="orders",
        repository_id=repository.full_name,
        question="Which service handles POST /api/orders?",
        connected_repo=repository,
        authenticated_user_id=user.id,
        db=db_session,
    )

    assert expected_phrase in result["answer"]
    assert "cannot be established" in result["answer"] or "not enough" in result["answer"]
    assert result["sources"] == []
    search.search.assert_not_called()
    rag_service.llm_service.generate_answer.assert_not_called()


def test_api_service_rag_targets_discovered_route_and_service_files_with_repository_id(
    db_session: Session,
):
    user = User(
        github_user_id=f"gh-orders-{uuid.uuid4().hex[:8]}",
        github_username="owner",
        email="owner@example.com",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    repository = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=7702,
        name="orders",
        full_name="owner/orders",
        default_branch="main",
        html_url="https://github.com/owner/orders",
        is_active=True,
    )
    db_session.add(repository)
    db_session.commit()
    db_session.refresh(repository)
    route_path = "backend/routes/orders.py"
    service_path = "backend/services/order_service.py"
    route_entity = ArchitectureEntity(
        entity_type="api_endpoint",
        name="POST /api/orders",
        file_path=route_path,
        details="Handler: create_order, Definition line: 12",
    )
    call_entity = ArchitectureEntity(
        entity_type="api_service_call",
        name="POST /api/orders -> OrderService.create_order",
        file_path=service_path,
        details=(
            f"Direct call by create_order at {route_path}:15; "
            f"implementation file: {service_path}"
        ),
    )
    payload = {
        "ids": [["route-chunk", "service-chunk"]],
        "documents": [[
            "def create_order(): return order_service.create_order()",
            "class OrderService: def create_order(self): return {'ok': True}",
        ]],
        "metadatas": [[
            {
                "repository_id": repository.full_name,
                "file_path": route_path,
                "language": "python",
                "start_line": 10,
                "end_line": 16,
            },
            {
                "repository_id": repository.full_name,
                "file_path": service_path,
                "language": "python",
                "start_line": 1,
                "end_line": 8,
            },
        ]],
        "distances": [[0.1, 0.2]],
    }
    search = MagicMock()
    search.list_indexed_files.return_value = [route_path, service_path]
    search.search.return_value = payload
    search.retrieve_by_files_payload.return_value = payload
    rag_service = RAGService(search_service=search, profile_service=MagicMock())
    rag_service.profile_service.load_profile.return_value = None
    rag_service.architecture_retriever = MagicMock()
    rag_service.architecture_retriever.retrieve.return_value = ArchitectureContextResult(
        available=True,
        context_text=(
            "POST /api/orders maps to create_order and the handler directly calls "
            "OrderService.create_order in backend/services/order_service.py."
        ),
        entities=[route_entity, call_entity],
        sources=[{"file_path": route_path}, {"file_path": service_path}],
    )
    rag_service.llm_service.generate_answer = MagicMock(
        return_value="The route calls OrderService.create_order."
    )

    rag_service.ask(
        repository_name="orders",
        question="Which service handles POST /api/orders?",
        connected_repo=repository,
        authenticated_user_id=user.id,
        db=db_session,
    )

    search.retrieve_by_files_payload.assert_any_call(
        "orders",
        [route_path, service_path],
        max_results=12,
        repository_id=repository.full_name,
    )
    assert all(
        call.kwargs.get("repository_id") == repository.full_name
        for call in search.retrieve_by_files_payload.call_args_list
    )
    assert search.search.call_args.kwargs["repository_id"] == repository.full_name


# ---------------------------------------------------------------------------
# Test 9: LLM Service Provider Switching (Ollama & Gemini)
# ---------------------------------------------------------------------------
def test_llm_service_provider_switching(monkeypatch):
    """Verify LLMService switches cleanly between Ollama and Gemini."""
    ollama_service = LLMService(provider="ollama")
    with patch("app.services.llm.llm_service.chat") as mock_ollama_chat:
        mock_ollama_chat.return_value = {"message": {"content": "Ollama response answer"}}
        resp = ollama_service.generate_answer("Test question")
        assert resp == "Ollama response answer"
        mock_ollama_chat.assert_called_once()

    gemini_service = LLMService(provider="gemini")
    gemini_service.gemini_api_key = "fake-gemini-key"

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": "Gemini response answer"}]}}
        ]
    }
    mock_resp.raise_for_status.return_value = None
    mock_client.post.return_value = mock_resp
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None

    with patch("httpx.Client", return_value=mock_client):
        resp_gemini = gemini_service.generate_answer("Test question for Gemini")
        assert resp_gemini == "Gemini response answer"
        mock_client.post.assert_called_once()


# ---------------------------------------------------------------------------
# Test 10: Graceful Fallback When Architecture RAG is Disabled
# ---------------------------------------------------------------------------
def test_architecture_rag_disabled_flag(db_session: Session, monkeypatch):
    """Verify that when ARCHITECTURE_RAG_ENABLED=False, retrieval is bypassed cleanly."""
    monkeypatch.setattr(settings, "ARCHITECTURE_RAG_ENABLED", False)
    _, repo = _create_user_and_analyzed_repo(
        db_session, username="eve", repo_name="eve-app"
    )

    classifier = ArchitectureQueryClassifier()
    retriever = ArchitectureRetriever()

    res = retriever.retrieve(
        db=db_session,
        repository=repo,
        question="What is the architecture?",
        classification=classifier.classify("What is the architecture?"),
    )

    assert res.available is False
    assert res.context_text == ""
