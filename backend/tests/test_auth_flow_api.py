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
def auth_api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage47"
    assertion_secret = "test-user-assertion-key-stage47"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.api_discovery_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.database_schema_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.auth_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(
        graph_service.auth_flow_service,
        "api_discovery_service",
        graph_service.api_discovery_service,
    )
    monkeypatch.setattr(
        graph_service.auth_flow_service,
        "declaration_service",
        graph_service.declaration_service,
    )

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-auth-1",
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
        name="alice-auth-repo",
        full_name="alice/alice-auth-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-auth-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2
    user2 = User(
        github_user_id="user-auth-2",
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
        name="bob-auth-repo",
        full_name="bob/bob-auth-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-auth-repo",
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

    # 1. FastAPI with security dependencies in app/main.py
    app_dir = repo1_dir / "app"
    app_dir.mkdir()
    (app_dir / "main.py").write_text(
        """from fastapi import FastAPI, Depends, Security
from fastapi.security import OAuth2PasswordBearer

app = FastAPI()
oauth2 = OAuth2PasswordBearer(tokenUrl="token")

def get_current_user(token: str = Depends(oauth2)):
    return {"user": "admin"}

@app.get("/api/users/me")
def read_current_user(user: dict = Depends(get_current_user)):
    return user

@app.delete("/api/admin/users/{user_id}")
def delete_user(user_id: int, user: dict = Security(get_current_user, scopes=["admin"])):
    return {"deleted": user_id}

@app.get("/health")
def health():
    return {"ok": True}
""",
        encoding="utf-8",
    )

    # 2. NextAuth & Frontend calls
    src_dir = repo1_dir / "src"
    src_dir.mkdir()
    (src_dir / "auth.ts").write_text(
        """import NextAuth from "next-auth";
import GithubProvider from "next-auth/providers/github";

export const { handlers, auth, signIn, signOut } = NextAuth({
    providers: [
        GithubProvider({ clientId: "gh_id", clientSecret: "gh_secret" }),
    ],
    session: { strategy: "jwt" },
});
""",
        encoding="utf-8",
    )

    (src_dir / "LoginButton.tsx").write_text(
        """import { signIn, signOut } from "next-auth/react";

export function LoginButton() {
    return (
        <div>
            <button onClick={() => signIn("github")}>Sign in</button>
            <button onClick={() => signOut()}>Sign out</button>
        </div>
    );
}
""",
        encoding="utf-8",
    )

    # 3. Hardcoded secret finding in config/secrets.py
    cfg_dir = repo1_dir / "config"
    cfg_dir.mkdir()
    (cfg_dir / "secrets.py").write_text(
        """# Configuration
JWT_SECRET = "super_secret_sample_key_123456789"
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


def test_auth_api_unauthorized_and_forbidden(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    # Analyze first as user 1
    h1 = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 1. Missing Authorization header -> 401
    res = client.get(f"/api/v1/analysis/architecture/{repo1.id}/auth/overview")
    assert res.status_code == 401

    # 2. Bob tries to access Alice's repo -> 403
    h2 = _auth_headers(
        "user-auth-2",
        env["service_secret"],
        env["assertion_secret"],
    )
    res_forbidden = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/overview",
        headers=h2,
    )
    assert res_forbidden.status_code == 403


def test_auth_overview_endpoint(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )

    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "b" * 40},
        headers=headers,
    )
    assert analyze_resp.status_code == 200

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/overview",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["repository_id"] == str(repo1.id)
    assert data["total_providers"] >= 1
    assert data["total_routes"] == 3
    assert data["protected_routes"] == 2
    assert data["public_routes"] == 1
    assert data["total_roles"] >= 1
    assert data["total_flows"] >= 2
    assert data["total_findings"] >= 1


def test_auth_providers_endpoint(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/providers",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    providers = data["providers"]
    names = {p["name"] for p in providers}
    assert "FastAPI Security" in names or "NextAuth.js" in names


def test_auth_routes_and_detail_endpoints(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    # 1. List routes
    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/routes",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 3
    routes = data["routes"]

    # 2. Filter by protection_status=protected
    res_prot = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/routes?protection_status=protected",
        headers=headers,
    )
    assert res_prot.status_code == 200
    assert res_prot.json()["total"] == 2

    # 3. Get route detail
    first_ep_id = routes[0]["endpoint_id"]
    encoded_id = quote(first_ep_id, safe="")
    res_det = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/routes/{encoded_id}",
        headers=headers,
    )
    assert res_det.status_code == 200
    det = res_det.json()
    assert det["endpoint_id"] == first_ep_id

    # 4. Route not found -> 404
    res_404 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/routes/nonexistent_id",
        headers=headers,
    )
    assert res_404.status_code == 404


def test_auth_permissions_and_flows_endpoints(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "e" * 40},
        headers=headers,
    )

    # 1. Permissions
    res_p = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/permissions",
        headers=headers,
    )
    assert res_p.status_code == 200
    data_p = res_p.json()
    assert data_p["total"] >= 1
    names = {rp["name"] for rp in data_p["roles_and_permissions"]}
    assert "admin" in names

    # 2. Flows
    res_f = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/flows",
        headers=headers,
    )
    assert res_f.status_code == 200
    data_f = res_f.json()
    assert data_f["total"] >= 2
    types = {fl["flow_type"] for fl in data_f["flows"]}
    assert "login_flow" in types


def test_auth_diagnostics_sanitizes_secrets(auth_api_test_env):
    env = auth_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers(
        "user-auth-1",
        env["service_secret"],
        env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "f" * 40},
        headers=headers,
    )

    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/auth/diagnostics",
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    findings = data["findings"]
    assert any(fn["category"] == "hardcoded_secret_indicator" for fn in findings)

    # Verify secret is never leaked
    for fn in findings:
        assert "super_secret_sample_key" not in fn["evidence"]
        assert "super_secret_sample_key" not in fn["message"]
        if fn["category"] == "hardcoded_secret_indicator":
            assert "***REDACTED***" in fn["evidence"]
