from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.analysis import graph_service
from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.repository.clone_service import repository_storage_path

sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


@pytest.fixture
def decl_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage44"
    assertion_secret = "test-user-assertion-key-stage44"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-decl-1",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)
    db.commit()
    db.refresh(user1)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=8801,
        name="alice-decl-repo",
        full_name="alice/alice-decl-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-decl-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2
    user2 = User(
        github_user_id="user-decl-2",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user2)

    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=8802,
        name="bob-decl-repo",
        full_name="bob/bob-decl-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-decl-repo",
    )
    db.add(repo2)
    db.commit()
    db.refresh(repo1)
    db.refresh(repo2)

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    # Create dummy repository source files on disk
    repo1_dir = repository_storage_path(
        tmp_path,
        repo1.name,
        f"github-repository-id:{repo1.github_repo_id}",
    )
    repo1_dir.mkdir(parents=True)

    app_dir = repo1_dir / "app"
    app_dir.mkdir()

    # File 1: models.py
    (app_dir / "models.py").write_text(
        '''"""User and Item domain models."""

class User:
    """User representation."""
    def __init__(self, username: str, email: str = ""):
        self.username = username
        self.email = email

    def get_display_name(self) -> str:
        return self.username

class Item:
    def __init__(self, title: str):
        self.title = title
''',
        encoding="utf-8",
    )

    # File 2: services.py
    (app_dir / "services.py").write_text(
        '''"""Service layer."""
from app.models import User

class UserService:
    """Authentication and user management."""
    def __init__(self, db_session):
        self.db = db_session

    def authenticate(self, username: str) -> bool:
        return True

    def _internal_check(self) -> None:
        pass

def create_user(username: str) -> User:
    return User(username)
''',
        encoding="utf-8",
    )

    # File 3: components.ts
    (repo1_dir / "components.ts").write_text(
        """export interface ButtonProps {
    label: string;
    onClick: () => void;
}

export function renderButton(props: ButtonProps): string {
    return props.label;
}
""",
        encoding="utf-8",
    )

    client = TestClient(app)

    yield {
        "client": client,
        "db": db,
        "service_secret": service_secret,
        "assertion_secret": assertion_secret,
        "user1": user1,
        "repo1": repo1,
        "user2": user2,
        "repo2": repo2,
        "repo1_dir": str(repo1_dir),
    }

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=sqlite_engine)


def _auth_headers(user_id: str, svc_secret: str, asr_secret: str) -> dict[str, str]:
    assertion = create_user_identity_assertion(github_user_id=user_id, secret=asr_secret)
    return {
        "Authorization": f"Bearer {svc_secret}",
        "X-User-Identity-Assertion": assertion,
        "X-GitHub-User-Id": user_id,
    }


def test_declarations_before_analysis_returns_404(decl_test_env):
    """Endpoints return 404 when repository has no active architecture graph."""
    client = decl_test_env["client"]
    repo1 = decl_test_env["repo1"]
    headers = _auth_headers(
        "user-decl-1",
        decl_test_env["service_secret"],
        decl_test_env["assertion_secret"],
    )

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations",
        headers=headers,
    )
    assert resp.status_code == 404
    assert "No active architecture graph found" in resp.json()["detail"]


def test_declarations_auth_and_ownership(decl_test_env):
    """Verifies 401 unauthenticated and 403 unauthorized access."""
    client = decl_test_env["client"]
    repo1 = decl_test_env["repo1"]
    repo1_dir = decl_test_env["repo1_dir"]

    # Analyze first as user 1
    h1 = _auth_headers(
        "user-decl-1", decl_test_env["service_secret"], decl_test_env["assertion_secret"]
    )
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 401 without auth headers
    r401 = client.get(f"/api/v1/analysis/architecture/{repo1.id}/declarations")
    assert r401.status_code == 401

    # 403 when User 2 requests User 1's repository
    h2 = _auth_headers(
        "user-decl-2", decl_test_env["service_secret"], decl_test_env["assertion_secret"]
    )
    r403 = client.get(f"/api/v1/analysis/architecture/{repo1.id}/declarations", headers=h2)
    assert r403.status_code == 403


def test_declarations_listing_and_filtering(decl_test_env):
    """Tests /declarations endpoint filtering and pagination."""
    client = decl_test_env["client"]
    repo1 = decl_test_env["repo1"]
    repo1_dir = decl_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-decl-1",
        decl_test_env["service_secret"],
        decl_test_env["assertion_secret"],
    )

    # Analyze repo
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "b" * 40},
        headers=headers,
    )
    assert analyze_resp.status_code == 200

    # 1. List all declarations
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] > 0
    all_names = [d["name"] for d in data["declarations"]]
    assert "User" in all_names
    assert "UserService" in all_names
    assert "ButtonProps" in all_names
    assert "renderButton" in all_names

    # 2. Filter by file_path
    resp_file = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?file_path=app/models.py",
        headers=headers,
    )
    assert resp_file.status_code == 200
    file_decls = resp_file.json()["declarations"]
    assert all(d["file_path"] == "app/models.py" for d in file_decls)

    # 3. Filter by declaration_type="class"
    resp_class = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?declaration_type=class",
        headers=headers,
    )
    assert resp_class.status_code == 200
    assert {d["name"] for d in resp_class.json()["declarations"]} == {
        "User",
        "Item",
        "UserService",
    }

    # 4. Filter by visibility="protected"
    resp_vis = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?visibility=protected",
        headers=headers,
    )
    assert resp_vis.status_code == 200
    assert len(resp_vis.json()["declarations"]) == 1
    assert resp_vis.json()["declarations"][0]["name"] == "_internal_check"

    # 5. Search query
    resp_q = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?query=authenticate",
        headers=headers,
    )
    assert resp_q.status_code == 200
    assert len(resp_q.json()["declarations"]) == 1
    assert resp_q.json()["declarations"][0]["name"] == "authenticate"

    # 6. Invalid file_path (path traversal) -> 400
    resp_bad = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?file_path=../etc/passwd",
        headers=headers,
    )
    assert resp_bad.status_code == 400

    # 7. Non-existent file_path -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations?file_path=unknown/file.py",
        headers=headers,
    )
    assert resp_nf.status_code == 404


def test_file_declarations_tree_endpoint(decl_test_env):
    """Tests /declarations/file breakdown and hierarchy nesting."""
    client = decl_test_env["client"]
    repo1 = decl_test_env["repo1"]
    repo1_dir = decl_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-decl-1",
        decl_test_env["service_secret"],
        decl_test_env["assertion_secret"],
    )

    # Analyze repo
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=headers,
    )

    # Query app/models.py
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/file?file_path=app/models.py",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["file_path"] == "app/models.py"
    assert data["classes_count"] == 2
    assert data["total_declarations"] >= 4

    top_names = [d["name"] for d in data["declarations"]]
    assert "User" in top_names
    assert "Item" in top_names

    # Verify children nested under User class
    user_item = next(d for d in data["declarations"] if d["name"] == "User")
    child_names = [c["name"] for c in user_item["children"]]
    assert "__init__" in child_names
    assert "get_display_name" in child_names

    # Query components.ts
    resp_ts = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/file?file_path=components.ts",
        headers=headers,
    )
    assert resp_ts.status_code == 200
    ts_data = resp_ts.json()
    assert ts_data["types_count"] == 1
    assert ts_data["functions_count"] == 1

    # Path traversal -> 400
    resp_bad = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/file?file_path=../../etc",
        headers=headers,
    )
    assert resp_bad.status_code == 400

    # Unknown file -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/file?file_path=nonexistent.py",
        headers=headers,
    )
    assert resp_nf.status_code == 404


def test_declaration_connections_endpoint(decl_test_env):
    """Tests /declarations/connections linking Stage 4.3 edges to declarations."""
    client = decl_test_env["client"]
    repo1 = decl_test_env["repo1"]
    repo1_dir = decl_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-decl-1",
        decl_test_env["service_secret"],
        decl_test_env["assertion_secret"],
    )

    # Analyze repo
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    # Query connections
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/connections",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1

    conn_symbols = [c["symbol_name"] for c in data["connections"]]
    assert "User" in conn_symbols

    user_conn = next(c for c in data["connections"] if c["symbol_name"] == "User")
    assert user_conn["source_file"] == "app/services.py"
    assert user_conn["target_file"] == "app/models.py"
    assert user_conn["target_declaration_type"] == "class"

    # Filter by source file
    resp_filtered = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations/connections?file_path=app/services.py",
        headers=headers,
    )
    assert resp_filtered.status_code == 200
    assert len(resp_filtered.json()["connections"]) >= 1
