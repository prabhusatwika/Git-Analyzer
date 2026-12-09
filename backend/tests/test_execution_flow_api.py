from __future__ import annotations

import uuid
from urllib.parse import quote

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
def execution_api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage48"
    assertion_secret = "test-user-assertion-key-stage48"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.api_discovery_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.database_schema_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.auth_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.execution_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(
        graph_service.execution_flow_service,
        "api_discovery_service",
        graph_service.api_discovery_service,
    )
    monkeypatch.setattr(
        graph_service.execution_flow_service,
        "declaration_service",
        graph_service.declaration_service,
    )

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-exec-1",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)
    db.commit()
    db.refresh(user1)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=9801,
        name="alice-exec-repo",
        full_name="alice/alice-exec-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-exec-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2
    user2 = User(
        github_user_id="user-exec-2",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user2)

    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=9802,
        name="bob-exec-repo",
        full_name="bob/bob-exec-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-exec-repo",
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
    (app_dir / "main.py").write_text(
        """import os
import subprocess
import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    secret_token = os.environ.get("SECRET_TOKEN")
    logger.info(f"Using token: {secret_token}")
    subprocess.run("echo safe", shell=True)
""",
        encoding="utf-8",
    )

    client = TestClient(app)

    yield {
        "client": client,
        "db": db,
        "user1": user1,
        "repo1": repo1,
        "user2": user2,
        "repo2": repo2,
        "service_secret": service_secret,
        "assertion_secret": assertion_secret,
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


def test_execution_api_unauthorized_and_forbidden(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    # Analyze first as user 1
    h1 = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 1. Missing Authorization header -> 401
    res = client.get(f"/api/v1/analysis/architecture/{repo1.id}/execution/overview")
    assert res.status_code == 401

    # 2. Bob tries to access Alice's repo -> 403
    h2 = _auth_headers("user-exec-2", env["service_secret"], env["assertion_secret"])
    res_forbidden = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/overview",
        headers=h2,
    )
    assert res_forbidden.status_code == 403


def test_execution_overview_endpoint(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "b" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/overview",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_entry_points"] >= 1
    assert data["total_call_edges"] >= 1
    assert data["total_sources"] >= 1
    assert data["total_sinks"] >= 1
    assert data["total_flows"] >= 1
    assert data["total_diagnostics"] >= 1


def test_execution_entry_points_endpoint(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/entry-points",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert len(data["entry_points"]) >= 1

    # Filter by entry_type
    res_filtered = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/entry-points?entry_type=cli",
        headers=headers,
    )
    assert res_filtered.status_code == 200
    data_filt = res_filtered.json()
    assert data_filt["total"] >= 1
    assert data_filt["entry_points"][0]["entry_type"] == "cli"


def test_function_calls_endpoint(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/calls?is_external=true",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert all(c["is_external"] is True for c in data["call_edges"])


def test_data_flows_and_detail_endpoints(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "e" * 40},
        headers=headers,
    )

    # 1. List flows
    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/flows",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    first_flow = data["flows"][0]
    flow_id = first_flow["flow_id"]

    # 2. Get flow detail
    detail_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/flows/{quote(flow_id, safe='')}",
        headers=headers,
    )
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert detail_data["flow"]["flow_id"] == flow_id

    # 3. Nonexistent flow detail -> 404
    missing_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/flows/nonexistent-flow-id",
        headers=headers,
    )
    assert missing_res.status_code == 404


def test_execution_diagnostics_endpoint(execution_api_test_env):
    env = execution_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-exec-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "f" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/execution/diagnostics",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    severities = {d["severity"] for d in data["diagnostics"]}
    assert "critical" in severities or "high" in severities
