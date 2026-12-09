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
def api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage45"
    assertion_secret = "test-user-assertion-key-stage45"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.api_discovery_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-api-1",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)
    db.commit()
    db.refresh(user1)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=9901,
        name="alice-api-repo",
        full_name="alice/alice-api-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-api-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2
    user2 = User(
        github_user_id="user-api-2",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user2)

    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=9902,
        name="bob-api-repo",
        full_name="bob/bob-api-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-api-repo",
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

    # 1. FastAPI routes in app/api.py
    (app_dir / "api.py").write_text(
        '''from fastapi import APIRouter, Depends

router = APIRouter()

@router.get("/users/{user_id}", response_model=UserResponse)
def get_user_endpoint(user_id: int):
    """Retrieve user endpoint."""
    return {}

@router.post("/users", dependencies=[Depends(verify_token)])
def create_user_endpoint(payload: UserCreate):
    """Create user endpoint."""
    return {}
''',
        encoding="utf-8",
    )

    # 2. Next.js App Router in src/app/api/health/route.ts
    src_app = repo1_dir / "src" / "app" / "api" / "health"
    src_app.mkdir(parents=True)
    (src_app / "route.ts").write_text(
        """import { NextResponse } from 'next/server';

export async function GET() {
    return NextResponse.json({ status: "healthy" });
}

export async function POST() {
    return NextResponse.json({ status: "updated" });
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


def test_api_endpoints_before_analysis_returns_404(api_test_env):
    """Endpoints return 404 when repository has no active architecture graph."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    headers = _auth_headers(
        "user-api-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis",
        headers=headers,
    )
    assert resp.status_code == 404
    assert "No active architecture graph found" in resp.json()["detail"]


def test_api_endpoints_auth_and_ownership(api_test_env):
    """Verifies 401 unauthenticated and 403 unauthorized access."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]

    # Analyze first as user 1
    h1 = _auth_headers(
        "user-api-1", api_test_env["service_secret"], api_test_env["assertion_secret"]
    )
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 401 without auth headers
    r401 = client.get(f"/api/v1/analysis/architecture/{repo1.id}/apis")
    assert r401.status_code == 401

    # 403 when User 2 requests User 1's repository
    h2 = _auth_headers(
        "user-api-2", api_test_env["service_secret"], api_test_env["assertion_secret"]
    )
    r403 = client.get(f"/api/v1/analysis/architecture/{repo1.id}/apis", headers=h2)
    assert r403.status_code == 403


def test_api_listing_and_filtering(api_test_env):
    """Tests /apis listing, filters, and pagination."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-api-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    # Analyze repo
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "b" * 40},
        headers=headers,
    )
    assert analyze_resp.status_code == 200

    # 1. List all endpoints
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 4
    paths = [e["route_path"] for e in data["endpoints"]]
    assert "/users/{user_id}" in paths
    assert "/users" in paths
    assert "/api/health" in paths

    # 2. Filter by framework="fastapi"
    resp_fw = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?framework=fastapi",
        headers=headers,
    )
    assert resp_fw.status_code == 200
    assert resp_fw.json()["total"] == 2
    assert all(e["framework"] == "fastapi" for e in resp_fw.json()["endpoints"])

    # 3. Filter by http_method="POST"
    resp_meth = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?http_method=POST",
        headers=headers,
    )
    assert resp_meth.status_code == 200
    assert resp_meth.json()["total"] == 2
    assert all(e["http_method"] == "POST" for e in resp_meth.json()["endpoints"])

    # 4. Search query
    resp_q = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?query=health",
        headers=headers,
    )
    assert resp_q.status_code == 200
    assert resp_q.json()["total"] == 2

    # 5. Filter by file_path
    resp_f = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?file_path=app/api.py",
        headers=headers,
    )
    assert resp_f.status_code == 200
    assert resp_f.json()["total"] == 2

    # 6. Invalid file_path (path traversal) -> 400
    resp_bad = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?file_path=../outside.py",
        headers=headers,
    )
    assert resp_bad.status_code == 400

    # 7. Non-existent file_path -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?file_path=missing.py",
        headers=headers,
    )
    assert resp_nf.status_code == 404

    # 8. Pagination
    p1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?limit=2&offset=0",
        headers=headers,
    ).json()
    assert len(p1["endpoints"]) == 2
    assert p1["is_truncated"]

    p2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis?limit=2&offset=2",
        headers=headers,
    ).json()
    assert len(p2["endpoints"]) == 2
    assert not p2["is_truncated"]


def test_api_summary_endpoint(api_test_env):
    """Tests /apis/summary endpoint."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-api-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    # Analyze repo
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=headers,
    )

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis/summary",
        headers=headers,
    )
    assert resp.status_code == 200
    summary = resp.json()
    assert summary["total_endpoints"] == 4
    assert summary["frameworks"] == {"fastapi": 2, "nextjs": 2}
    assert summary["http_methods"] == {"GET": 2, "POST": 2}
    assert summary["files_count"] == 2
    assert summary["total_dynamic"] == 1  # /users/{user_id}


def test_api_endpoint_detail(api_test_env):
    """Tests /apis/{endpoint_id} detail lookup."""
    client = api_test_env["client"]
    repo1 = api_test_env["repo1"]
    repo1_dir = api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-api-1",
        api_test_env["service_secret"],
        api_test_env["assertion_secret"],
    )

    # Analyze repo
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    # List to get an endpoint ID
    list_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis",
        headers=headers,
    )
    ep = list_resp.json()["endpoints"][0]
    ep_id = ep["endpoint_id"]

    # Detail request
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis/{quote(ep_id, safe='')}",
        headers=headers,
    )
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["endpoint_id"] == ep_id
    assert detail["route_path"] == ep["route_path"]

    # Non-existent endpoint ID -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis/nonexistent::GET::/fake::1",
        headers=headers,
    )
    assert resp_nf.status_code == 404
