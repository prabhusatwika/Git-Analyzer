import time
import uuid
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1 import repositories as repo_api
from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.github_repository import RepositoryResponse
from app.services.repository.clone_service import CloneService, redact_sensitive_url

test_sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_sqlite_engine)


@pytest.fixture
def multi_tenant_env(monkeypatch, tmp_path):
    service_secret = "test-internal-service-secret-789"
    assertion_secret = "test-user-identity-secret-456"

    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)

    Base.metadata.create_all(bind=test_sqlite_engine)
    db = TestSessionLocal()

    # User 1: Alice
    user1 = User(
        id=uuid.uuid4(),
        github_user_id="github-alice",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)

    # User 2: Bob
    user2 = User(
        id=uuid.uuid4(),
        github_user_id="github-bob",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user1)
    db.refresh(user2)

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield {
            "client": client,
            "db": db,
            "user1": user1,
            "user2": user2,
            "service_secret": service_secret,
            "assertion_secret": assertion_secret,
            "tmp_path": tmp_path,
        }

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=test_sqlite_engine)


def make_auth_headers(
    user_id: str,
    username: str = "",
    email: str | None = None,
    service_secret: str = "test-internal-service-secret-789",
    assertion_secret: str = "test-user-identity-secret-456",
    expires_in: int = 300,
    issued_at: int | None = None,
    tampered: bool = False,
) -> dict[str, str]:
    token = create_user_identity_assertion(
        github_user_id=user_id,
        username=username,
        email=email,
        secret=assertion_secret,
        expires_in=expires_in,
        issued_at=issued_at,
    )
    if tampered:
        token = token[:-5] + "XXXXX"

    return {
        "Authorization": f"Bearer {service_secret}",
        "X-User-Identity-Assertion": token,
        "X-GitHub-User-Id": user_id,
        "X-GitHub-Username": username,
    }


# ============================================================================
# 1. Two users connecting different repositories simultaneously & switching
# ============================================================================


def test_two_users_connect_different_repositories_simultaneously(multi_tenant_env, monkeypatch):
    """
    Demonstrates that User 1 and User 2 connect different repositories,
    and their active repository selections remain completely isolated in PostgreSQL,
    with ZERO cross-talk or overwrite via global state.
    """
    client = multi_tenant_env["client"]
    user1 = multi_tenant_env["user1"]
    user2 = multi_tenant_env["user2"]

    alice_headers = make_auth_headers(user1.github_user_id, user1.github_username, user1.email)
    bob_headers = make_auth_headers(user2.github_user_id, user2.github_username, user2.email)

    fake_github = MagicMock()

    def fake_get_repo(url):
        url_str = str(url)
        if "alice" in url_str:
            return RepositoryResponse(
                github_id=101,
                name="alice-repo",
                full_name="alice/alice-repo",
                owner="alice",
                description="Alice project",
                language="Python",
                stars=10,
                forks=2,
                open_issues=0,
                default_branch="main",
                visibility="public",
                html_url="https://github.com/alice/alice-repo",
                clone_url="https://github.com/alice/alice-repo.git",
                updated_at="2026-01-01T00:00:00Z",
            )
        return RepositoryResponse(
            github_id=202,
            name="bob-repo",
            full_name="bob/bob-repo",
            owner="bob",
            description="Bob project",
            language="TypeScript",
            stars=25,
            forks=5,
            open_issues=1,
            default_branch="main",
            visibility="public",
            html_url="https://github.com/bob/bob-repo",
            clone_url="https://github.com/bob/bob-repo.git",
            updated_at="2026-02-01T00:00:00Z",
        )

    fake_github.get_public_repository.side_effect = fake_get_repo
    fake_clone = MagicMock()
    fake_clone.clone_repository.side_effect = (
        lambda clone_url, repository_name, storage_identity: (
            f"/clones/{storage_identity}/{repository_name}"
        )
    )
    fake_indexer = MagicMock()
    fake_indexer.index_repository.return_value = {"chunks_indexed": 15, "batches": 1}

    monkeypatch.setattr(repo_api, "github_service", fake_github)
    monkeypatch.setattr(repo_api, "clone_service", fake_clone)
    monkeypatch.setattr(repo_api, "indexing_service", fake_indexer)

    # 1. Alice connects alice/alice-repo
    resp1 = client.post(
        "/api/v1/repositories/public",
        json={"url": "https://github.com/alice/alice-repo"},
        headers=alice_headers,
    )
    assert resp1.status_code == 200
    alice_repo_data = resp1.json()
    assert alice_repo_data["repository"]["full_name"] == "alice/alice-repo"

    # 2. Bob connects bob/bob-repo
    resp2 = client.post(
        "/api/v1/repositories/public",
        json={"url": "https://github.com/bob/bob-repo"},
        headers=bob_headers,
    )
    assert resp2.status_code == 200
    bob_repo_data = resp2.json()
    assert bob_repo_data["repository"]["full_name"] == "bob/bob-repo"
    clone_storage_ids = [
        call.kwargs["storage_identity"] for call in fake_clone.clone_repository.call_args_list
    ]
    assert clone_storage_ids == [101, 202]

    # 3. Verify Alice's current active repository is alice/alice-repo
    alice_curr = client.get("/api/v1/repositories/current", headers=alice_headers)
    assert alice_curr.status_code == 200
    assert alice_curr.json()["full_name"] == "alice/alice-repo"
    assert alice_curr.json()["name"] == "alice-repo"

    # 4. Verify Bob's current active repository is bob/bob-repo
    bob_curr = client.get("/api/v1/repositories/current", headers=bob_headers)
    assert bob_curr.status_code == 200
    assert bob_curr.json()["full_name"] == "bob/bob-repo"
    assert bob_curr.json()["name"] == "bob-repo"

    # 5. Alice's state was NOT overwritten by Bob!
    alice_recheck = client.get("/api/v1/repositories/current", headers=alice_headers)
    assert alice_recheck.status_code == 200
    assert alice_recheck.json()["full_name"] == "alice/alice-repo"


def test_user_a_switching_repositories_does_not_affect_user_b(multi_tenant_env, monkeypatch):
    """
    User A has multiple repositories and switches between them.
    User B's selected repository remains completely unchanged.
    """
    client = multi_tenant_env["client"]
    db = multi_tenant_env["db"]
    user1 = multi_tenant_env["user1"]
    user2 = multi_tenant_env["user2"]

    alice_headers = make_auth_headers(user1.github_user_id, user1.github_username, user1.email)
    bob_headers = make_auth_headers(user2.github_user_id, user2.github_username, user2.email)

    # Seed User 1 with two repositories
    repo_a1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=101,
        name="alice-repo-1",
        full_name="alice/alice-repo-1",
        default_branch="main",
        html_url="https://github.com/alice/alice-repo-1",
        is_active=False,
    )
    repo_a2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=102,
        name="alice-repo-2",
        full_name="alice/alice-repo-2",
        default_branch="main",
        html_url="https://github.com/alice/alice-repo-2",
        is_active=True,
    )
    # Seed User 2 with one repository
    repo_b = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=201,
        name="bob-repo-main",
        full_name="bob/bob-repo-main",
        default_branch="main",
        html_url="https://github.com/bob/bob-repo-main",
        is_active=True,
    )
    db.add_all([repo_a1, repo_a2, repo_b])
    db.commit()

    # User 1 lists repositories
    list_resp = client.get("/api/v1/repositories/user", headers=alice_headers)
    assert list_resp.status_code == 200
    user1_repos = list_resp.json()
    assert len(user1_repos) == 2

    # User 1 switches active repository from repo-2 to repo-1
    switch_resp = client.post(f"/api/v1/repositories/{repo_a1.id}/select", headers=alice_headers)
    assert switch_resp.status_code == 200
    assert switch_resp.json()["id"] == str(repo_a1.id)
    assert switch_resp.json()["name"] == "alice-repo-1"

    # User 1's active repo is now repo-1
    u1_curr = client.get("/api/v1/repositories/current", headers=alice_headers)
    assert u1_curr.status_code == 200
    assert u1_curr.json()["id"] == str(repo_a1.id)
    assert u1_curr.json()["name"] == "alice-repo-1"

    # User 2's active repo is STILL repo_b, completely unaffected
    u2_curr = client.get("/api/v1/repositories/current", headers=bob_headers)
    assert u2_curr.status_code == 200
    assert u2_curr.json()["id"] == str(repo_b.id)
    assert u2_curr.json()["name"] == "bob-repo-main"


# ============================================================================
# 2. Cross-user access rejection & authorization tests
# ============================================================================


def test_user_a_cannot_access_or_switch_to_user_b_repository(multi_tenant_env):
    """
    User A cannot select, disconnect, or chat with User B's repository.
    Strictly rejected with 403 Forbidden or 404 Not Found.
    """
    client = multi_tenant_env["client"]
    db = multi_tenant_env["db"]
    user1 = multi_tenant_env["user1"]
    user2 = multi_tenant_env["user2"]

    alice_headers = make_auth_headers(user1.github_user_id, user1.github_username, user1.email)

    # Bob's private repository
    bob_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=999,
        name="bobs-secret-repo",
        full_name="bob/bobs-secret-repo",
        default_branch="main",
        html_url="https://github.com/bob/bobs-secret-repo",
        is_active=True,
    )
    db.add(bob_repo)
    db.commit()

    # 1. Alice attempts to select Bob's repo ID -> 403 Forbidden
    select_resp = client.post(f"/api/v1/repositories/{bob_repo.id}/select", headers=alice_headers)
    assert select_resp.status_code == 403
    assert "Access denied" in select_resp.json()["detail"]

    # 2. Alice attempts to delete Bob's repo ID -> 404 (not found among Alice's repos)
    del_resp = client.delete(f"/api/v1/repositories/{bob_repo.id}", headers=alice_headers)
    assert del_resp.status_code == 404

    # Chat does not reveal whether the foreign repository exists.
    chat_resp = client.post(
        "/api/v1/chat",
        json={"repository_name": "bob/bobs-secret-repo", "question": "What is in here?"},
        headers=alice_headers,
    )
    assert chat_resp.status_code == 404
    assert "No active connected repository" in chat_resp.json()["detail"]


# ============================================================================
# 3. Vector-store and Chat retrieval isolation
# ============================================================================


def test_cross_repository_chat_and_vector_retrieval_isolation(multi_tenant_env, monkeypatch):
    """
    Verifies that chat requests correctly forward the repository_id and
    retrieve only chunks belonging to the authorized repository.
    """
    from app.api.v1 import chat as chat_api

    client = multi_tenant_env["client"]
    db = multi_tenant_env["db"]
    user1 = multi_tenant_env["user1"]

    alice_headers = make_auth_headers(user1.github_user_id, user1.github_username, user1.email)

    alice_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=111,
        name="alice-rag-repo",
        full_name="alice/alice-rag-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-rag-repo",
        is_active=True,
    )
    db.add(alice_repo)
    db.commit()

    mock_rag = MagicMock()
    mock_rag.ask.return_value = {
        "answer": "Grounded answer strictly for alice-rag-repo.",
        "context_used": 1500,
        "sources": [{"file_path": "main.py", "language": "Python"}],
    }
    monkeypatch.setattr(chat_api, "rag_service", mock_rag)

    resp = client.post(
        "/api/v1/chat",
        json={
            "repository_name": "alice/alice-rag-repo",
            "question": "Explain the architecture.",
        },
        headers=alice_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Grounded answer strictly for alice-rag-repo."

    # Verify rag_service.ask was called with target repository_id="alice/alice-rag-repo"
    mock_rag.ask.assert_called_once()
    call_kwargs = mock_rag.ask.call_args.kwargs
    call_repo_id = call_kwargs.get("repository_id") or mock_rag.ask.call_args[1].get(
        "repository_id"
    )
    assert call_repo_id == "alice/alice-rag-repo"
    assert call_kwargs["authenticated_user_id"] == user1.id


# ============================================================================
# 4. Missing and invalid repository IDs
# ============================================================================


def test_missing_and_invalid_repository_ids(multi_tenant_env):
    """Malformed or nonexistent repository IDs fail with 404."""
    client = multi_tenant_env["client"]
    user1 = multi_tenant_env["user1"]
    alice_headers = make_auth_headers(user1.github_user_id, user1.github_username, user1.email)

    # 1. Invalid UUID string format
    resp1 = client.post("/api/v1/repositories/not-a-valid-uuid/select", headers=alice_headers)
    assert resp1.status_code == 404
    assert "Invalid repository ID format" in resp1.json()["detail"]

    # 2. Non-existent UUID
    random_uuid = str(uuid.uuid4())
    resp2 = client.post(f"/api/v1/repositories/{random_uuid}/select", headers=alice_headers)
    assert resp2.status_code == 404
    assert "not found" in resp2.json()["detail"]

    # 3. Chat with completely non-existent repository
    resp3 = client.post(
        "/api/v1/chat",
        json={"repository_name": "nonexistent/ghost-repo", "question": "Hello"},
        headers=alice_headers,
    )
    assert resp3.status_code == 404


def test_chat_requires_connected_repository_for_authenticated_user(multi_tenant_env, monkeypatch):
    from app.api.v1 import chat as chat_api

    user = multi_tenant_env["user1"]
    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    response = multi_tenant_env["client"].post(
        "/api/v1/chat",
        json={"repository_name": "someone/arbitrary-private-repo", "question": "Show code"},
        headers=make_auth_headers(user.github_user_id, user.github_username),
    )
    assert response.status_code == 404
    assert response.json()["detail"] == (
        "No active connected repository is available for this chat request."
    )
    rag.ask.assert_not_called()


def test_chat_rejects_foreign_repository_uuid_and_canonical_name(
    multi_tenant_env, monkeypatch
):
    from app.api.v1 import chat as chat_api

    db = multi_tenant_env["db"]
    client = multi_tenant_env["client"]
    alice, bob = multi_tenant_env["user1"], multi_tenant_env["user2"]
    bob_repo = ConnectedRepository(
        user_id=bob.id,
        github_repo_id=191919,
        name="private-api",
        full_name="bob/private-api",
        html_url="https://github.com/bob/private-api",
        is_active=True,
    )
    db.add(bob_repo)
    db.commit()
    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    headers = make_auth_headers(alice.github_user_id, alice.github_username)

    by_id = client.post(
        "/api/v1/chat",
        json={
            "repository_name": "bob/private-api",
            "repository_id": str(bob_repo.id),
            "question": "Show code",
        },
        headers=headers,
    )
    by_name = client.post(
        "/api/v1/chat",
        json={"repository_name": "bob/private-api", "question": "Show code"},
        headers=headers,
    )
    assert by_id.status_code == by_name.status_code == 404
    assert by_id.json() == by_name.json()
    rag.ask.assert_not_called()


def test_chat_rejects_mismatched_and_malformed_repository_identity(
    multi_tenant_env, monkeypatch
):
    from app.api.v1 import chat as chat_api

    db = multi_tenant_env["db"]
    client = multi_tenant_env["client"]
    alice = multi_tenant_env["user1"]
    repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=192020,
        name="owned-api",
        full_name="alice/owned-api",
        html_url="https://github.com/alice/owned-api",
        is_active=True,
    )
    db.add(repo)
    db.commit()
    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    headers = make_auth_headers(alice.github_user_id, alice.github_username)

    mismatched = client.post(
        "/api/v1/chat",
        json={
            "repository_name": "alice/different-api",
            "repository_id": str(repo.id),
            "question": "Show code",
        },
        headers=headers,
    )
    malformed = client.post(
        "/api/v1/chat",
        json={"repository_id": "not-a-uuid", "question": "Show code"},
        headers=headers,
    )
    assert mismatched.status_code == malformed.status_code == 404
    rag.ask.assert_not_called()


def test_chat_rejects_disconnected_repository_and_anonymous_user(
    multi_tenant_env, monkeypatch
):
    from app.api.v1 import chat as chat_api

    db = multi_tenant_env["db"]
    client = multi_tenant_env["client"]
    alice = multi_tenant_env["user1"]
    repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=192121,
        name="inactive-api",
        full_name="alice/inactive-api",
        html_url="https://github.com/alice/inactive-api",
        is_active=False,
    )
    db.add(repo)
    db.commit()
    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    inactive = client.post(
        "/api/v1/chat",
        json={"repository_name": "alice/inactive-api", "question": "Show code"},
        headers=make_auth_headers(alice.github_user_id, alice.github_username),
    )
    anonymous = client.post(
        "/api/v1/chat",
        json={"repository_name": "alice/inactive-api", "question": "Show code"},
    )
    assert inactive.status_code == 404
    assert anonymous.status_code == 401
    rag.ask.assert_not_called()


def test_conflicting_canonical_repository_identities_fail_closed(multi_tenant_env, monkeypatch):
    from app.api.v1 import chat as chat_api

    db = multi_tenant_env["db"]
    client = multi_tenant_env["client"]
    alice, bob = multi_tenant_env["user1"], multi_tenant_env["user2"]
    alice_repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=192221,
        name="reused-name",
        full_name="same/reused-name",
        html_url="https://github.com/same/reused-name",
        is_active=True,
    )
    bob_repo = ConnectedRepository(
        user_id=bob.id,
        github_repo_id=192222,
        name="reused-name",
        full_name="same/reused-name",
        html_url="https://github.com/same/reused-name",
        is_active=True,
    )
    db.add_all([alice_repo, bob_repo])
    db.commit()
    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    response = client.post(
        "/api/v1/chat",
        json={"repository_name": "same/reused-name", "question": "Show code"},
        headers=make_auth_headers(alice.github_user_id, alice.github_username),
    )
    assert response.status_code == 404
    rag.ask.assert_not_called()


def test_rag_boundary_requires_same_active_owner(multi_tenant_env):
    from app.services.rag.rag_service import RAGService

    db = multi_tenant_env["db"]
    alice, bob = multi_tenant_env["user1"], multi_tenant_env["user2"]
    repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=193001,
        name="owned-api",
        full_name="alice/owned-api",
        html_url="https://github.com/alice/owned-api",
        is_active=True,
    )
    db.add(repo)
    db.commit()
    search = MagicMock()
    service = RAGService(search_service=search)

    with pytest.raises(ValueError, match="ownership context"):
        service.ask(
            repository_name=repo.name,
            repository_id=repo.full_name,
            question="Explain the architecture.",
            connected_repo=repo,
            authenticated_user_id=bob.id,
            db=db,
        )
    search.search.assert_not_called()


def test_rag_uses_canonical_identity_for_manifest_dense_and_profile(
    multi_tenant_env, monkeypatch
):
    from app.core.config import settings
    from app.services.rag.rag_service import RAGService

    db = multi_tenant_env["db"]
    alice = multi_tenant_env["user1"]
    repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=193002,
        name="owned-api",
        full_name="alice/owned-api",
        html_url="https://github.com/alice/owned-api",
        is_active=True,
    )
    db.add(repo)
    db.commit()
    monkeypatch.setattr(settings, "ARCHITECTURE_RAG_ENABLED", False)

    class SearchStub:
        def __init__(self):
            self.manifest_ids = []
            self.search_ids = []

        def list_indexed_files(self, repository_id):
            self.manifest_ids.append(repository_id)
            return []

        def search(self, *, repository_name, query, n_results, repository_id=None, **kwargs):
            self.search_ids.append(repository_id)
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    search = SearchStub()
    profile_service = MagicMock()
    profile_service.load_profile.return_value = None
    service = RAGService(search_service=search, profile_service=profile_service)
    service.ask(
        repository_name=repo.name,
        repository_id=repo.full_name,
        question="What does the repository do?",
        connected_repo=repo,
        authenticated_user_id=alice.id,
        db=db,
    )

    assert search.manifest_ids and set(search.manifest_ids) == {repo.full_name}
    assert search.search_ids == [repo.full_name]
    assert [call.args[0] for call in profile_service.load_profile.call_args_list] == [
        repo.full_name,
        repo.full_name,
    ]


def test_disconnect_cleanup_scopes_shared_basename_artifacts(multi_tenant_env, monkeypatch):
    from app.services.repository_cleanup_service import disconnect_repository_with_cleanup

    db = multi_tenant_env["db"]
    alice, bob = multi_tenant_env["user1"], multi_tenant_env["user2"]
    alice_repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=194001,
        name="shared",
        full_name="alice/shared",
        html_url="https://github.com/alice/shared",
        is_active=True,
    )
    bob_repo = ConnectedRepository(
        user_id=bob.id,
        github_repo_id=194002,
        name="shared",
        full_name="bob/shared",
        html_url="https://github.com/bob/shared",
        is_active=True,
    )
    db.add_all([alice_repo, bob_repo])
    db.commit()
    indexing = MagicMock()
    indexing.delete_repository_embeddings.return_value = True
    clone = MagicMock()

    disconnect_repository_with_cleanup(
        db, alice_repo, indexing_service=indexing, clone_service=clone
    )

    indexing.delete_repository_embeddings.assert_called_once_with(
        "shared", repository_id="alice/shared"
    )
    indexing.delete_repository_bm25_index.assert_called_once_with("alice/shared")
    indexing.delete_repository_profile.assert_called_once_with("alice/shared")
    clone.delete_repository.assert_called_once_with("shared", storage_identity=194001)
    assert db.query(ConnectedRepository).filter(ConnectedRepository.id == bob_repo.id).one()


def test_cleanup_failure_keeps_chat_closed_and_retry_succeeds(multi_tenant_env, monkeypatch):
    from app.api.v1 import chat as chat_api
    from app.services.repository_cleanup_service import (
        RepositoryCleanupError,
        disconnect_repository_with_cleanup,
    )

    db = multi_tenant_env["db"]
    client = multi_tenant_env["client"]
    alice = multi_tenant_env["user1"]
    repo = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=194101,
        name="retry-api",
        full_name="alice/retry-api",
        html_url="https://github.com/alice/retry-api",
        is_active=True,
    )
    db.add(repo)
    db.commit()
    indexing = MagicMock()
    indexing.delete_repository_embeddings.side_effect = [False, True]
    clone = MagicMock()

    with pytest.raises(RepositoryCleanupError):
        disconnect_repository_with_cleanup(
            db, repo, indexing_service=indexing, clone_service=clone
        )
    db.refresh(repo)
    assert repo.is_active is False
    assert repo.status == "disconnecting"

    rag = MagicMock()
    monkeypatch.setattr(chat_api, "rag_service", rag)
    blocked = client.post(
        "/api/v1/chat",
        json={
            "repository_name": repo.full_name,
            "repository_id": str(repo.id),
            "question": "Show code",
        },
        headers=make_auth_headers(alice.github_user_id, alice.github_username),
    )
    assert blocked.status_code == 404
    rag.ask.assert_not_called()

    disconnect_repository_with_cleanup(
        db, repo, indexing_service=indexing, clone_service=clone
    )
    assert db.query(ConnectedRepository).filter(ConnectedRepository.id == repo.id).first() is None
    indexing.delete_repository_embeddings.assert_called_with(
        "retry-api", repository_id="alice/retry-api"
    )
    clone.delete_repository.assert_called_once_with("retry-api", storage_identity=194101)


def test_cleanup_preserves_artifacts_still_referenced_by_another_user(multi_tenant_env):
    from app.services.repository_cleanup_service import disconnect_repository_with_cleanup

    db = multi_tenant_env["db"]
    alice, bob = multi_tenant_env["user1"], multi_tenant_env["user2"]
    first = ConnectedRepository(
        user_id=alice.id,
        github_repo_id=194201,
        name="same-repo",
        full_name="shared/same-repo",
        html_url="https://github.com/shared/same-repo",
        is_active=True,
    )
    second = ConnectedRepository(
        user_id=bob.id,
        github_repo_id=194201,
        name="same-repo",
        full_name="shared/same-repo",
        html_url="https://github.com/shared/same-repo",
        is_active=True,
    )
    db.add_all([first, second])
    db.commit()
    indexing, clone = MagicMock(), MagicMock()

    disconnect_repository_with_cleanup(
        db, first, indexing_service=indexing, clone_service=clone
    )

    indexing.delete_repository_embeddings.assert_not_called()
    indexing.delete_repository_bm25_index.assert_not_called()
    indexing.delete_repository_profile.assert_not_called()
    clone.delete_repository.assert_not_called()
    assert db.query(ConnectedRepository).filter(ConnectedRepository.id == second.id).one()


# ============================================================================
# 5. Expired and tampered sessions
# ============================================================================


def test_expired_and_tampered_sessions_rejected(multi_tenant_env):
    """Expired assertions and tampered signatures fail closed with 401."""
    client = multi_tenant_env["client"]
    user1 = multi_tenant_env["user1"]

    # 1. Expired assertion token
    now = int(time.time())
    expired_headers = make_auth_headers(
        user1.github_user_id,
        user1.github_username,
        issued_at=now - 600,
        expires_in=300,  # Expired 300s ago
    )
    resp_exp = client.get("/api/v1/repositories/current", headers=expired_headers)
    assert resp_exp.status_code == 401
    assert "expired" in resp_exp.json()["detail"]

    # 2. Tampered signature
    tampered_headers = make_auth_headers(
        user1.github_user_id,
        user1.github_username,
        tampered=True,
    )
    resp_tamp = client.get("/api/v1/repositories/current", headers=tampered_headers)
    assert resp_tamp.status_code == 401
    assert "signature" in resp_tamp.json()["detail"].lower()

    # 3. Client header spoofing (X-GitHub-User-Id does not match assertion sub)
    spoofed_headers = make_auth_headers(
        user1.github_user_id,
        user1.github_username,
    )
    spoofed_headers["X-GitHub-User-Id"] = "attacker-user-id"
    resp_spoof = client.get("/api/v1/repositories/current", headers=spoofed_headers)
    assert resp_spoof.status_code == 401
    assert "does not match verified assertion" in resp_spoof.json()["detail"]


# ============================================================================
# 6. Malicious clone URLs and path traversal protection
# ============================================================================


def test_secure_clone_url_validation_and_path_containment():
    """
    Validates that CloneService strictly prevents SSRF, command injection,
    untrusted protocols, and path traversal.
    """
    service = CloneService()

    # 1. Path traversal in repository_name
    with pytest.raises(ValueError, match="Path traversal detected"):
        service.validate_repository_name("../evil_dir")

    with pytest.raises(ValueError, match="Path traversal detected"):
        service.validate_repository_name("..\\windows\\system32")

    with pytest.raises(ValueError, match="Path traversal detected"):
        service.validate_repository_name("nested/subdir")

    # 2. Command injection in repository_name
    with pytest.raises(ValueError, match="cannot start with a dash"):
        service.validate_repository_name("--upload-pack=evil")

    # 3. Command injection in clone_url
    with pytest.raises(ValueError, match="cannot begin with command flags"):
        service.validate_clone_url("--upload-pack=evil")

    # 4. Forbidden protocols
    for bad_proto in [
        "file:///etc/passwd",
        "ssh://git@github.com/org/repo.git",
        "git://github.com/org/repo.git",
        "ext::sh -c evil",
        "fd::1",
    ]:
        with pytest.raises(ValueError, match="Forbidden clone protocol"):
            service.validate_clone_url(bad_proto)

    # 5. Untrusted clone hosts (SSRF)
    for bad_host in [
        "https://169.254.169.254/latest/meta-data",
        "https://evil.com/attacker/malicious.git",
        "https://bitbucket.org/user/repo.git",
    ]:
        with pytest.raises(ValueError, match="Untrusted clone host"):
            service.validate_clone_url(bad_host)

    # 6. Valid GitHub clone URLs succeed
    valid_https = service.validate_clone_url("https://github.com/vercel/next.js")
    assert valid_https == "https://github.com/vercel/next.js"

    valid_git_suffix = service.validate_clone_url("https://github.com/octocat/Hello-World.git")
    assert valid_git_suffix == "https://github.com/octocat/Hello-World.git"

    # 7. Sensitive URL credentials redaction
    sensitive_url = "https://token_user:ghp_secretToken123@github.com/org/private-repo.git"
    redacted = redact_sensitive_url(sensitive_url)
    assert "ghp_secretToken123" not in redacted
    assert "***" in redacted
