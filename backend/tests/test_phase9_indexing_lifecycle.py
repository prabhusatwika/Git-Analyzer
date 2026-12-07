import uuid
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1 import repositories as repo_api
from app.core import database as db_module
from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.github_repository import RepositoryResponse
from app.services.indexing.indexing_coordinator import (
    recover_stale_indexing_jobs,
)


@pytest.fixture
def test_db_setup():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = Session()

    def get_test_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[db_module.get_db] = get_test_db

    yield {"engine": engine, "db": db, "session_factory": Session}

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=engine)


def _make_headers(user_id: str, username: str = "") -> dict[str, str]:
    token = create_user_identity_assertion(
        github_user_id=user_id,
        username=username or f"user-{user_id}",
        secret=settings.USER_IDENTITY_ASSERTION_SECRET,
    )
    return {
        "Authorization": f"Bearer {settings.INTERNAL_API_SECRET}",
        "X-User-Identity-Assertion": token,
        "X-GitHub-User-Id": user_id,
    }


def test_health_ready_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/v1/health/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["database"] == "connected"
        assert data["storage"] == "writable"


def test_recover_stale_indexing_jobs(test_db_setup):
    db = test_db_setup["db"]
    session_factory = test_db_setup["session_factory"]

    user = User(
        id=uuid.uuid4(),
        github_user_id="user-stale-1",
        github_username="userstale",
    )
    db.add(user)
    db.commit()

    stale_repo_1 = ConnectedRepository(
        user_id=user.id,
        github_repo_id=111,
        name="stale-1",
        full_name="userstale/stale-1",
        html_url="https://github.com/userstale/stale-1",
        status="indexing",
        stage="cloning",
        progress_pct=15,
        is_active=True,
    )
    ready_repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=222,
        name="ready-1",
        full_name="userstale/ready-1",
        html_url="https://github.com/userstale/ready-1",
        status="ready",
        stage="completed",
        progress_pct=100,
        is_active=False,
    )
    db.add(stale_repo_1)
    db.add(ready_repo)
    db.commit()

    # Run recovery
    recovered = recover_stale_indexing_jobs(session_factory)
    assert recovered == 1

    # Verify stale repo is marked failed
    db.refresh(stale_repo_1)
    assert stale_repo_1.status == "failed"
    assert stale_repo_1.stage == "failed"
    assert "interrupted" in stale_repo_1.error_message.lower()

    db.refresh(ready_repo)
    assert ready_repo.status == "ready"
    assert ready_repo.stage == "completed"


def test_repository_status_endpoint_and_multi_tenant_isolation(test_db_setup):
    db = test_db_setup["db"]

    alice = User(
        id=uuid.uuid4(),
        github_user_id="user-alice",
        github_username="alice",
    )
    bob = User(
        id=uuid.uuid4(),
        github_user_id="user-bob",
        github_username="bob",
    )
    db.add_all([alice, bob])
    db.commit()

    repo_alice = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=101,
        name="alice-repo",
        full_name="alice/alice-repo",
        html_url="https://github.com/alice/alice-repo",
        status="ready",
        stage="completed",
        progress_pct=100,
        is_active=True,
    )
    repo_bob = ConnectedRepository(
        user_id=bob.id,
        github_repo_id=202,
        name="bob-repo",
        full_name="bob/bob-repo",
        html_url="https://github.com/bob/bob-repo",
        status="indexing",
        stage="embedding",
        progress_pct=65,
        is_active=True,
    )
    db.add_all([repo_alice, repo_bob])
    db.commit()

    alice_headers = _make_headers("user-alice", "alice")
    bob_headers = _make_headers("user-bob", "bob")

    with TestClient(app) as client:
        # 1. Alice queries current status
        alice_curr = client.get("/api/v1/repositories/current/status", headers=alice_headers)
        assert alice_curr.status_code == 200
        alice_curr_data = alice_curr.json()
        assert alice_curr_data["full_name"] == "alice/alice-repo"
        assert alice_curr_data["status"] == "ready"
        assert alice_curr_data["progress_pct"] == 100

        # 2. Bob queries current status
        bob_curr = client.get("/api/v1/repositories/current/status", headers=bob_headers)
        assert bob_curr.status_code == 200
        bob_curr_data = bob_curr.json()
        assert bob_curr_data["full_name"] == "bob/bob-repo"
        assert bob_curr_data["status"] == "indexing"
        assert bob_curr_data["stage"] == "embedding"
        assert bob_curr_data["progress_pct"] == 65

        # 3. Alice queries her own repo by id
        alice_by_id = client.get(
            f"/api/v1/repositories/{repo_alice.id}/status", headers=alice_headers
        )
        assert alice_by_id.status_code == 200
        assert alice_by_id.json()["repository_id"] == str(repo_alice.id)

        # 4. Multi-tenant isolation: Alice CANNOT access Bob's repository status
        forbidden_resp = client.get(
            f"/api/v1/repositories/{repo_bob.id}/status", headers=alice_headers
        )
        assert forbidden_resp.status_code == 404


def test_duplicate_indexing_prevention(test_db_setup, monkeypatch):
    from app.services.indexing.indexing_coordinator import coordinator

    db = test_db_setup["db"]
    user = User(
        id=uuid.uuid4(),
        github_user_id="user-dup-tester",
        github_username="duptester",
    )
    db.add(user)
    db.commit()

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=8888,
        name="dup-repo",
        full_name="org/dup-repo",
        owner="org",
        description="Duplicate test",
        language="Python",
        stars=1,
        forks=0,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/org/dup-repo",
        clone_url="https://github.com/org/dup-repo.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    monkeypatch.setattr(repo_api, "github_service", fake_github)

    # Register an active job for this user and repo in coordinator
    coordinator._register_job(user.id, 8888)

    try:
        assert coordinator.is_job_active(user.id, 8888) is True

        headers = _make_headers("user-dup-tester", "duptester")
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/repositories/public",
                json={"url": "https://github.com/org/dup-repo"},
                headers=headers,
            )
            # Must be rejected with 409 Conflict
            assert resp.status_code == 409
            assert "already in progress" in resp.json()["detail"]
    finally:
        coordinator._unregister_job(user.id, 8888)


def test_background_indexing_trigger_returns_202(test_db_setup, monkeypatch):
    from app.services.indexing.indexing_coordinator import coordinator

    db = test_db_setup["db"]
    user = User(
        id=uuid.uuid4(),
        github_user_id="user-bg-tester",
        github_username="bgtester",
    )
    db.add(user)
    db.commit()

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=9999,
        name="bg-repo",
        full_name="org/bg-repo",
        owner="org",
        description="Background test",
        language="Python",
        stars=1,
        forks=0,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/org/bg-repo",
        clone_url="https://github.com/org/bg-repo.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    monkeypatch.setattr(repo_api, "github_service", fake_github)

    mock_enqueue = MagicMock()
    monkeypatch.setattr(coordinator, "enqueue_pipeline", mock_enqueue)

    headers = _make_headers("user-bg-tester", "bgtester")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/repositories/public?background=true",
            json={"url": "https://github.com/org/bg-repo"},
            headers=headers,
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "indexing"
        assert data["stage"] == "queued"
        assert data["progress_pct"] == 5
        assert mock_enqueue.called


def test_failed_interrupted_repository_can_be_queued_for_retry(test_db_setup, monkeypatch):
    from app.services.indexing.indexing_coordinator import coordinator

    db = test_db_setup["db"]
    user = User(
        github_user_id="user-retry-after-restart",
        github_username="retry-owner",
    )
    db.add(user)
    db.commit()
    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=9988,
        name="retry-repo",
        full_name="org/retry-repo",
        html_url="https://github.com/org/retry-repo",
        status="failed",
        stage="failed",
        progress_pct=0,
        error_message="Indexing interrupted by server restart. Reindex this repository.",
    )
    db.add(repo)
    db.commit()

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=9988,
        name="retry-repo",
        full_name="org/retry-repo",
        owner="org",
        description="Retry test",
        language="Python",
        stars=1,
        forks=0,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/org/retry-repo",
        clone_url="https://github.com/org/retry-repo.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    monkeypatch.setattr(repo_api, "github_service", fake_github)
    mock_enqueue = MagicMock()
    monkeypatch.setattr(coordinator, "enqueue_pipeline", mock_enqueue)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/repositories/public?background=true",
            json={"url": "https://github.com/org/retry-repo"},
            headers=_make_headers("user-retry-after-restart", "retry-owner"),
        )

    db.refresh(repo)
    assert response.status_code == 202
    assert repo.status == "indexing"
    assert repo.stage == "queued"
    assert repo.progress_pct == 5
    assert repo.error_message is None
    assert mock_enqueue.called


def test_rate_limiter_logic():
    from app.core.rate_limit import RateLimiter

    rl = RateLimiter()
    key = "test-rate-limit-client"
    assert rl.is_allowed(key, max_requests=2, window_seconds=10.0) is True
    assert rl.is_allowed(key, max_requests=2, window_seconds=10.0) is True
    assert rl.is_allowed(key, max_requests=2, window_seconds=10.0) is False
    rl.clear()
    assert rl.is_allowed(key, max_requests=2, window_seconds=10.0) is True


def test_deletion_rejected_while_indexing(test_db_setup):
    db = test_db_setup["db"]
    user = User(
        id=uuid.uuid4(),
        github_user_id="user-del-test",
        github_username="deltest",
    )
    db.add(user)
    db.commit()

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=777,
        name="del-test-repo",
        full_name="deltest/del-test-repo",
        html_url="https://github.com/deltest/del-test-repo",
        status="indexing",
        stage="embedding",
        progress_pct=50,
        is_active=True,
    )
    db.add(repo)
    db.commit()

    headers = _make_headers("user-del-test", "deltest")
    with TestClient(app) as client:
        # Attempt to delete current repo while indexing
        resp1 = client.delete("/api/v1/repositories/current", headers=headers)
        assert resp1.status_code == 409
        assert "while indexing is in progress" in resp1.json()["detail"]

        # Attempt to delete by id while indexing
        resp2 = client.delete(f"/api/v1/repositories/{repo.id}", headers=headers)
        assert resp2.status_code == 409
        assert "while indexing is in progress" in resp2.json()["detail"]


def test_terminal_state_protection(test_db_setup):
    from app.services.indexing.indexing_coordinator import coordinator

    db = test_db_setup["db"]
    session_factory = test_db_setup["session_factory"]

    user = User(
        id=uuid.uuid4(),
        github_user_id="user-term-test",
        github_username="termtest",
    )
    db.add(user)
    db.commit()

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=987,
        name="term-repo",
        full_name="termtest/term-repo",
        html_url="https://github.com/termtest/term-repo",
        status="ready",
        stage="completed",
        progress_pct=100,
        is_active=True,
    )
    db.add(repo)
    db.commit()

    # Attempt in-flight update with status="indexing" on a repo that is already "ready"
    coordinator._update_stage(
        session_factory,
        repo.id,
        status="indexing",
        stage="chunking",
        progress_pct=40,
    )

    db.refresh(repo)
    # Status and stage must remain terminal "ready" and "completed"
    assert repo.status == "ready"
    assert repo.stage == "completed"
    assert repo.progress_pct == 100
