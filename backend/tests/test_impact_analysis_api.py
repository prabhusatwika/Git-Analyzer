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
def impact_api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage49"
    assertion_secret = "test-user-assertion-key-stage49"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.api_discovery_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.database_schema_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.auth_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.execution_flow_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.impact_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1 (Alice)
    user1 = User(
        github_user_id="user-impact-1",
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
        name="alice-impact-repo",
        full_name="alice/alice-impact-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-impact-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2 (Bob)
    user2 = User(
        github_user_id="user-impact-2",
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
        name="bob-impact-repo",
        full_name="bob/bob-impact-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-impact-repo",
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

    # models.py
    (repo1_dir / "models.py").write_text(
        """from sqlalchemy import Column, Integer, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class UserModel(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True)
""",
        encoding="utf-8",
    )

    # services.py
    (repo1_dir / "services.py").write_text(
        """import models

def fetch_user_by_id(user_id: int):
    return {"id": user_id, "username": "alice"}
""",
        encoding="utf-8",
    )

    # main.py
    (repo1_dir / "main.py").write_text(
        """from fastapi import FastAPI
import services

app = FastAPI()

@app.get("/api/users/{user_id}")
def get_user_route(user_id: int):
    return services.fetch_user_by_id(user_id)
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


def test_impact_api_unauthorized_and_forbidden(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    # Analyze first as Alice
    h1 = _auth_headers("user-impact-1", env["service_secret"], env["assertion_secret"])
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 1. Missing Authorization header -> 401
    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "models.py"},
    )
    assert res.status_code == 401

    # 2. Bob tries to access Alice's repo -> 403
    h2 = _auth_headers("user-impact-2", env["service_secret"], env["assertion_secret"])
    res_forbidden = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "models.py"},
        headers=h2,
    )
    assert res_forbidden.status_code == 403


def test_file_impact_api_endpoint(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-impact-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    # 1. Invalid path traversal
    bad_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "../../../etc/passwd"},
        headers=headers,
    )
    assert bad_res.status_code == 400

    # 2. Non-existent file
    not_found = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "nonexistent.py"},
        headers=headers,
    )
    assert not_found.status_code == 404

    # 3. Successful file impact for models.py
    res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "models.py", "max_depth": 3, "limit": 10, "offset": 0},
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["target_file"] == "models.py"
    assert "impacted_entities" in data
    assert isinstance(data["impacted_entities"], list)
    assert data["total_impacted"] >= 1
    assert data["direct_impact_count"] >= 1


def test_declaration_and_api_impact_endpoints(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-impact-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "e" * 40},
        headers=headers,
    )

    # Get declarations from declaration endpoint to find a valid declaration_id
    decl_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/declarations",
        headers=headers,
    )
    assert decl_res.status_code == 200
    declarations = decl_res.json().get("declarations", [])
    assert len(declarations) > 0

    target_decl = declarations[0]
    decl_id = target_decl["declaration_id"]

    # Test declaration impact
    imp_decl_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/declaration/{quote(decl_id, safe='')}",
        params={"max_depth": 3},
        headers=headers,
    )
    assert imp_decl_res.status_code == 200
    decl_data = imp_decl_res.json()
    assert decl_data["target_declaration_id"] == decl_id
    assert decl_data["target_name"] == target_decl["name"]
    assert "impacted_entities" in decl_data

    # Test non-existent declaration -> 404
    missing_decl = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/declaration/nonexistent-decl-id",
        headers=headers,
    )
    assert missing_decl.status_code == 404

    # Get endpoints from API discovery endpoint
    api_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/apis",
        headers=headers,
    )
    assert api_res.status_code == 200
    endpoints = api_res.json().get("endpoints", [])
    if endpoints:
        ep_id = endpoints[0]["endpoint_id"]
        imp_api_res = client.get(
            f"/api/v1/analysis/architecture/{repo1.id}/impact/api/{quote(ep_id, safe='')}",
            params={"max_depth": 2},
            headers=headers,
        )
        assert imp_api_res.status_code == 200
        api_data = imp_api_res.json()
        assert api_data["target_endpoint_id"] == ep_id
        assert api_data["http_method"] == endpoints[0]["http_method"]


def test_model_impact_summary_and_diagnostics_endpoints(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-impact-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "f" * 40},
        headers=headers,
    )

    # 1. Database Model impact endpoint
    model_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/model/UserModel",
        headers=headers,
    )
    assert model_res.status_code == 200
    model_data = model_res.json()
    assert model_data["target_model_name"] == "UserModel"
    assert "impacted_entities" in model_data

    # Non-existent model -> 404
    missing_model = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/model/NonExistentModel",
        headers=headers,
    )
    assert missing_model.status_code == 404

    # 2. Impact Summary endpoint
    summary_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/summary",
        headers=headers,
    )
    assert summary_res.status_code == 200
    summary_data = summary_res.json()
    assert summary_data["total_files"] >= 3
    assert "highest_impact_files" in summary_data
    assert "circular_dependency_files_count" in summary_data

    # 3. Impact Diagnostics endpoint
    diag_res = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/diagnostics",
        headers=headers,
    )
    assert diag_res.status_code == 200
    diag_data = diag_res.json()
    assert "diagnostics" in diag_data
    assert "total" in diag_data
    assert isinstance(diag_data["diagnostics"], list)


def test_impact_api_no_active_graph_returns_404(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo2 = env["repo2"]

    # Repo2 has no active graph analyzed yet
    h2 = _auth_headers("user-impact-2", env["service_secret"], env["assertion_secret"])
    res = client.get(
        f"/api/v1/analysis/architecture/{repo2.id}/impact/file",
        params={"file_path": "main.py"},
        headers=h2,
    )
    assert res.status_code == 404
    assert "No active architecture graph found" in res.json()["detail"]

    summary_res = client.get(
        f"/api/v1/analysis/architecture/{repo2.id}/impact/summary",
        headers=h2,
    )
    assert summary_res.status_code == 404


def test_file_impact_pagination_and_depth(impact_api_test_env):
    env = impact_api_test_env
    client = env["client"]
    repo1 = env["repo1"]
    repo1_dir = env["repo1_dir"]

    headers = _auth_headers("user-impact-1", env["service_secret"], env["assertion_secret"])
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "1" * 40},
        headers=headers,
    )

    # File impact with limit=1
    res1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "models.py", "max_depth": 3, "limit": 1, "offset": 0},
        headers=headers,
    )
    assert res1.status_code == 200
    d1 = res1.json()
    assert len(d1["impacted_entities"]) == 1
    if d1["total_impacted"] > 1:
        assert d1["is_truncated"] is True

    # File impact with offset=1
    res2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/impact/file",
        params={"file_path": "models.py", "max_depth": 3, "limit": 1, "offset": 1},
        headers=headers,
    )
    assert res2.status_code == 200
    d2 = res2.json()
    assert len(d2["impacted_entities"]) <= 1
    if len(d2["impacted_entities"]) == 1 and len(d1["impacted_entities"]) == 1:
        assert d1["impacted_entities"][0]["entity_id"] != d2["impacted_entities"][0]["entity_id"]
