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
def db_api_test_env(monkeypatch, tmp_path):
    service_secret = "test-service-secret-key-stage46"
    assertion_secret = "test-user-assertion-key-stage46"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.declaration_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.api_discovery_service, "storage_root", tmp_path)
    monkeypatch.setattr(graph_service.database_schema_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 & Repo 1
    user1 = User(
        github_user_id="user-db-1",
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
        name="alice-db-repo",
        full_name="alice/alice-db-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-db-repo",
    )
    db.add(repo1)

    # User 2 & Repo 2
    user2 = User(
        github_user_id="user-db-2",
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
        name="bob-db-repo",
        full_name="bob/bob-db-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-db-repo",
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

    # 1. SQLAlchemy models in app/models.py
    app_dir = repo1_dir / "app"
    app_dir.mkdir()
    (app_dir / "models.py").write_text(
        """from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    email: Mapped[str] = mapped_column(String(100), unique=True)
    posts: Mapped[list["Post"]] = relationship("Post", back_populates="author")

class Post(Base):
    __tablename__ = "posts"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    author: Mapped["User"] = relationship("User", back_populates="posts")
""",
        encoding="utf-8",
    )

    # 2. Prisma schema in prisma/schema.prisma
    prisma_dir = repo1_dir / "prisma"
    prisma_dir.mkdir()
    (prisma_dir / "schema.prisma").write_text(
        """model Profile {
  id     Int    @id @default(autoincrement())
  bio    String?
  userId Int    @unique
}
""",
        encoding="utf-8",
    )

    # 3. Alembic migration
    versions_dir = repo1_dir / "alembic" / "versions"
    versions_dir.mkdir(parents=True)
    (versions_dir / "0001_initial.py").write_text(
        """revision = '0001_initial'
down_revision = None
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


def test_database_endpoints_before_analysis_returns_404(db_api_test_env):
    """Endpoints return 404 when repository has no active architecture graph."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    headers = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/overview",
        headers=headers,
    )
    assert resp.status_code == 404
    assert "No active architecture graph found" in resp.json()["detail"]


def test_database_endpoints_auth_and_ownership(db_api_test_env):
    """Verifies 401 unauthenticated and 403 unauthorized access."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    repo1_dir = db_api_test_env["repo1_dir"]

    # Analyze first as user 1
    h1 = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "a" * 40},
        headers=h1,
    )
    assert analyze_resp.status_code == 200

    # 401 without auth headers
    r401 = client.get(f"/api/v1/analysis/architecture/{repo1.id}/database/overview")
    assert r401.status_code == 401

    # 403 when User 2 requests User 1's repository
    h2 = _auth_headers(
        "user-db-2",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )
    r403 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/overview",
        headers=h2,
    )
    assert r403.status_code == 403


def test_database_overview_endpoint(db_api_test_env):
    """Tests /database/overview metrics endpoint."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    repo1_dir = db_api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )

    # Analyze
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "b" * 40},
        headers=headers,
    )
    assert analyze_resp.status_code == 200

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/overview",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_models"] == 3  # User, Post, Profile
    assert data["total_tables"] == 3
    assert data["total_migrations"] == 1
    assert data["orm_frameworks"] == {"prisma": 1, "sqlalchemy": 2}
    assert data["total_duplicates"] == 0


def test_database_models_listing_and_filtering(db_api_test_env):
    """Tests /database/models listing, filters, and pagination."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    repo1_dir = db_api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )

    # Analyze
    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "c" * 40},
        headers=headers,
    )

    # 1. List all models
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    names = [m["model_name"] for m in data["models"]]
    assert "User" in names
    assert "Post" in names
    assert "Profile" in names

    # 2. Filter by orm_framework="sqlalchemy"
    resp_fw = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?orm_framework=sqlalchemy",
        headers=headers,
    )
    assert resp_fw.status_code == 200
    assert resp_fw.json()["total"] == 2
    assert all(m["orm_framework"] == "sqlalchemy" for m in resp_fw.json()["models"])

    # 3. Filter by query="profile"
    resp_q = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?query=profile",
        headers=headers,
    )
    assert resp_q.status_code == 200
    assert resp_q.json()["total"] == 1
    assert resp_q.json()["models"][0]["model_name"] == "Profile"

    # 4. Filter by file_path
    resp_fp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?file_path=app/models.py",
        headers=headers,
    )
    assert resp_fp.status_code == 200
    assert resp_fp.json()["total"] == 2

    # 5. Invalid file_path (path traversal) -> 400
    resp_bad = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?file_path=../outside.py",
        headers=headers,
    )
    assert resp_bad.status_code == 400

    # 6. Nonexistent file_path -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?file_path=missing.py",
        headers=headers,
    )
    assert resp_nf.status_code == 404

    # 7. Pagination
    p1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models?limit=2&offset=0",
        headers=headers,
    ).json()
    assert len(p1["models"]) == 2
    assert p1["is_truncated"]


def test_database_model_detail_endpoint(db_api_test_env):
    """Tests /database/models/{model_name} endpoint."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    repo1_dir = db_api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "d" * 40},
        headers=headers,
    )

    # 1. Successful lookup
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models/User",
        headers=headers,
    )
    assert resp.status_code == 200
    user_data = resp.json()
    assert user_data["model_name"] == "User"
    assert user_data["table_name"] == "users"
    assert len(user_data["columns"]) == 3
    assert len(user_data["relationships"]) == 1

    # 2. Case-insensitive lookup by table name
    resp_table = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models/posts",
        headers=headers,
    )
    assert resp_table.status_code == 200
    assert resp_table.json()["model_name"] == "Post"

    # 3. Not found -> 404
    resp_nf = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/models/UnknownModel",
        headers=headers,
    )
    assert resp_nf.status_code == 404


def test_database_relationships_and_migrations(db_api_test_env):
    """Tests /database/relationships and /database/migrations endpoints."""
    client = db_api_test_env["client"]
    repo1 = db_api_test_env["repo1"]
    repo1_dir = db_api_test_env["repo1_dir"]
    headers = _auth_headers(
        "user-db-1",
        db_api_test_env["service_secret"],
        db_api_test_env["assertion_secret"],
    )

    client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        json={"repository_path": repo1_dir, "commit_hash": "e" * 40},
        headers=headers,
    )

    # Relationships
    r_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/relationships",
        headers=headers,
    )
    assert r_resp.status_code == 200
    r_data = r_resp.json()
    assert r_data["total"] == 2
    sources = [r["source_model"] for r in r_data["relationships"]]
    assert "User" in sources
    assert "Post" in sources

    # Filter relationships by source_model
    r_filtered = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/relationships?source_model=Post",
        headers=headers,
    )
    assert r_filtered.status_code == 200
    assert r_filtered.json()["total"] == 1
    assert r_filtered.json()["relationships"][0]["target_model"] == "User"

    # Migrations
    m_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/database/migrations",
        headers=headers,
    )
    assert m_resp.status_code == 200
    m_data = m_resp.json()
    assert m_data["total"] == 1
    assert m_data["migrations"][0]["orm_framework"] == "alembic"
    assert m_data["migrations"][0]["version_or_name"] == "0001_initial"
