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
def api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage43"
    assertion_secret = "test-user-assertion-key-stage43"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-dep-1",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)
    db.commit()
    db.refresh(user1)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=7701,
        name="alice-dep-repo",
        full_name="alice/alice-dep-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-dep-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2 (Unrelated user)
    user2 = User(
        github_user_id="user-dep-2",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user2)

    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=7702,
        name="bob-dep-repo",
        full_name="bob/bob-dep-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-dep-repo",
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
    # File 1: main.py imports models and services
    (repo1_dir / "main.py").write_text(
        "from app.models import User, Item\nfrom app.services import UserService\n",
        encoding="utf-8",
    )
    app_dir = repo1_dir / "app"
    app_dir.mkdir()
    # File 2: models.py
    (app_dir / "models.py").write_text("class User: pass\nclass Item: pass\n", encoding="utf-8")
    # File 3: services.py imports models
    (app_dir / "services.py").write_text(
        "from app.models import User\nclass UserService: pass\n",
        encoding="utf-8",
    )
    # File 4: cycle_a.py and cycle_b.py creating a cycle
    (repo1_dir / "cycle_a.py").write_text("import cycle_b\n", encoding="utf-8")
    (repo1_dir / "cycle_b.py").write_text("import cycle_a\n", encoding="utf-8")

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


def test_dependency_endpoints_before_analysis_returns_404(api_test_env):
    """Endpoints return 404 when repository has no active architecture graph."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    headers = _auth_headers(
        "user-dep-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/overview",
        headers=headers,
    )
    assert resp.status_code == 404
    assert "No active architecture graph found" in resp.json()["detail"]


def test_dependency_endpoints_lifecycle_and_traversal(api_test_env):
    """Full lifecycle: analyze repo, then query overview, ego, path, cycles, diagnostics."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-dep-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    # 1. Analyze repository
    valid_sha = "1234567890abcdef1234567890abcdef12345678"
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": repo1_dir, "commit_hash": valid_sha},
    )
    assert analyze_resp.status_code == 200

    # 2. Query overview
    overview_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/overview",
        headers=headers,
    )
    assert overview_resp.status_code == 200
    overview_data = overview_resp.json()
    assert overview_data["repository_id"] == str(repo1.id)
    assert overview_data["commit_hash"] == valid_sha
    assert len(overview_data["nodes"]) >= 4
    assert len(overview_data["edges"]) >= 3
    assert not overview_data["is_truncated"]

    # 3. Query ego network for main.py (should have dependencies models.py and services.py)
    ego_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/ego?file_path=main.py&depth=2&direction=both",
        headers=headers,
    )
    assert ego_resp.status_code == 200
    ego_data = ego_resp.json()
    assert ego_data["focus_file"] == "main.py"
    assert len(ego_data["direct_dependencies"]) >= 1
    # Check transitive deps
    assert "app/models.py" in ego_data["transitive_dependencies"]

    # 4. Query shortest path: main.py -> app/models.py
    path_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/path?source_file=main.py&target_file=app/models.py",
        headers=headers,
    )
    assert path_resp.status_code == 200
    path_data = path_resp.json()
    assert path_data["found"] is True
    assert path_data["distance"] == 1
    assert path_data["path"] == ["main.py", "app/models.py"]

    # 5. Query cycles: cycle_a.py <-> cycle_b.py
    cycles_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/cycles",
        headers=headers,
    )
    assert cycles_resp.status_code == 200
    cycles_data = cycles_resp.json()
    assert len(cycles_data["strongly_connected_components"]) >= 1
    scc0 = cycles_data["strongly_connected_components"][0]
    assert scc0["size"] == 2
    assert set(scc0["member_files"]) == {"cycle_a.py", "cycle_b.py"}
    assert len(cycles_data["sample_cycles"]) >= 1

    # 6. Query diagnostics: clean repository should have 0 quarantined
    diag_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/diagnostics",
        headers=headers,
    )
    assert diag_resp.status_code == 200
    diag_data = diag_resp.json()
    assert diag_data["total_quarantined"] == 0


def test_dependency_endpoints_path_validation(api_test_env):
    """Path traversal sequences, drive prefixes, and unknown files are rejected."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-dep-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    # First analyze
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
    )

    # Path traversal -> 400
    resp_traversal = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/ego?file_path=../secret.py",
        headers=headers,
    )
    assert resp_traversal.status_code == 400
    assert "path traversal" in resp_traversal.json()["detail"]

    # Windows drive prefix -> 400
    resp_drive = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/path?source_file=C:\\Windows\\win.ini&target_file=main.py",
        headers=headers,
    )
    assert resp_drive.status_code == 400
    assert "drive-prefixed" in resp_drive.json()["detail"]

    # Nonexistent file -> 404
    resp_missing = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/ego?file_path=missing_file.py",
        headers=headers,
    )
    assert resp_missing.status_code == 404
    assert "not found in active" in resp_missing.json()["detail"]


def test_dependency_endpoints_two_tier_auth_enforcement(api_test_env):
    """Endpoints require valid service secret and user ownership (401 / 403)."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]

    headers_user1 = _auth_headers(
        "user-dep-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers_user1,
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
    )

    # 1. Unauthenticated (no headers) -> 401
    resp_unauth = client.get(f"/api/v1/analysis/architecture/{repo1.id}/graph/overview")
    assert resp_unauth.status_code == 401

    # 2. Authenticated as user 2 (does NOT own repo 1) -> 403 Forbidden
    headers_user2 = _auth_headers(
        "user-dep-2",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )
    resp_forbidden = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/graph/overview",
        headers=headers_user2,
    )
    assert resp_forbidden.status_code == 403
    assert "Access denied" in resp_forbidden.json()["detail"]
