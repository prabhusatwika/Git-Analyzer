import base64
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.github_repository import RepositoryResponse
from app.services.github.github_service import GitHubService
from app.services.repository.clone_service import CloneService

sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


def _auth_headers(
    github_user_id: str,
    username: str = "",
    email: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    assertion = create_user_identity_assertion(
        github_user_id=github_user_id,
        username=username,
        email=email,
        secret="test-assertion-secret",
    )
    headers = {
        "Authorization": "Bearer test-internal-secret",
        "X-User-Identity-Assertion": assertion,
        "X-GitHub-User-Id": github_user_id,
    }
    if username:
        headers["X-GitHub-Username"] = username
    if email:
        headers["X-GitHub-Email"] = email
    if extra:
        headers.update(extra)
    return headers


@pytest.fixture
def private_repo_env(monkeypatch):
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", "test-internal-secret")
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", "test-assertion-secret")

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client, db

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=sqlite_engine)


def test_github_service_fetches_private_repository_with_token(monkeypatch):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": 99901,
        "name": "secret-vault",
        "full_name": "company/secret-vault",
        "owner": {"login": "company"},
        "description": "Internal secrets and configs",
        "language": "Python",
        "stargazers_count": 42,
        "forks_count": 3,
        "open_issues_count": 1,
        "default_branch": "main",
        "visibility": "private",
        "private": True,
        "clone_url": "https://github.com/company/secret-vault.git",
        "html_url": "https://github.com/company/secret-vault",
        "updated_at": "2026-11-01T00:00:00Z",
    }
    mock_get = MagicMock(return_value=mock_response)
    monkeypatch.setattr(requests, "get", mock_get)

    service = GitHubService()
    token = "ghp_secureTokenTest123456789"
    repo = service.get_public_repository(
        "https://github.com/company/secret-vault",
        auth_token=token,
    )

    assert repo.name == "secret-vault"
    assert repo.full_name == "company/secret-vault"
    assert repo.visibility == "private"

    mock_get.assert_called_once()
    called_headers = mock_get.call_args.kwargs.get("headers", {})
    assert called_headers.get("Authorization") == f"Bearer {token}"


def test_github_service_error_handling_401_403_404(monkeypatch):
    service = GitHubService()

    # 401 Unauthorized
    resp_401 = MagicMock(status_code=401)
    monkeypatch.setattr(requests, "get", MagicMock(return_value=resp_401))
    with pytest.raises(ValueError, match="invalid or expired token"):
        service.get_public_repository(
            "https://github.com/company/secret-vault",
            auth_token="bad_token",
        )

    # 403 Forbidden / Rate limit
    resp_403 = MagicMock(status_code=403)
    monkeypatch.setattr(requests, "get", MagicMock(return_value=resp_403))
    with pytest.raises(ValueError, match="forbidden"):
        service.get_public_repository(
            "https://github.com/company/secret-vault",
            auth_token="bad_token",
        )

    # 404 Not Found or private access denied
    resp_404 = MagicMock(status_code=404)
    monkeypatch.setattr(requests, "get", MagicMock(return_value=resp_404))
    with pytest.raises(ValueError, match="access denied for private repository"):
        service.get_public_repository("https://github.com/company/secret-vault")


def test_clone_service_sets_ephemeral_git_headers_and_never_persists_token(tmp_path, monkeypatch):
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    captured_env = {}

    def fake_clone_from(url, to_path, **kwargs):
        captured_env.update(kwargs.get("env", {}))
        dst = Path(to_path)
        dst.mkdir(parents=True, exist_ok=True)
        git_dir = dst / ".git"
        git_dir.mkdir(parents=True, exist_ok=True)
        # Standard .git/config with clean remote URL
        config_file = git_dir / "config"
        config_text = f"[core]\n\trepositoryformatversion = 0\n[remote \"origin\"]\n\turl = {url}\n"
        config_file.write_text(config_text, encoding="utf-8")

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", fake_clone_from)

    token = "ghp_ultraSecretTokenValue999"
    dest = service.clone_repository(
        clone_url="https://github.com/org/private-repo.git",
        repository_name="private-repo",
        auth_token=token,
    )

    assert dest == str(
        service.get_repository_directory(
            "private-repo", clone_url="https://github.com/org/private-repo.git"
        )
    )
    assert captured_env.get("GIT_TERMINAL_PROMPT") == "0"
    assert captured_env.get("GIT_CONFIG_COUNT") == "1"
    assert captured_env.get("GIT_CONFIG_KEY_0") == "http.extraheader"

    expected_auth_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    assert captured_env.get("GIT_CONFIG_VALUE_0") == f"Authorization: Basic {expected_auth_b64}"

    # Verify config on disk contains NO tokens
    config_path = Path(dest) / ".git" / "config"
    assert config_path.exists()
    content = config_path.read_text(encoding="utf-8")
    assert token not in content
    assert "x-access-token" not in content


def test_clone_service_redacts_tokens_from_error_messages(tmp_path, monkeypatch):
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    token = "ghp_leakProbeToken777"
    raw_error = f"fatal: Authentication failed for https://x-access-token:{token}@github.com/org/private-repo.git"

    def fail_clone_from(url, to_path, **kwargs):
        raise RuntimeError(raw_error)

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", fail_clone_from)

    with pytest.raises(RuntimeError) as exc_info:
        service.clone_repository(
            clone_url="https://github.com/org/private-repo.git",
            repository_name="private-repo",
            auth_token=token,
        )

    error_str = str(exc_info.value)
    assert token not in error_str
    assert "[REDACTED]" in error_str


def test_api_connect_private_repository_endpoint(private_repo_env, monkeypatch):
    client, db = private_repo_env

    # Setup User in DB
    user = User(
        github_user_id="user_priv_1",
        github_username="carol",
        email="carol@example.com",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    mock_repo_response = RepositoryResponse(
        github_id=88801,
        name="carol-private",
        full_name="carol/carol-private",
        owner="carol",
        description="Private repo",
        language="TypeScript",
        stars=10,
        forks=2,
        open_issues=0,
        default_branch="main",
        visibility="private",
        clone_url="https://github.com/carol/carol-private.git",
        html_url="https://github.com/carol/carol-private",
        updated_at="2026-11-01T00:00:00Z",
    )

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = mock_repo_response

    fake_clone = MagicMock()
    fake_clone.clone_repository.return_value = "/clones/carol-private"

    fake_indexing = MagicMock()
    fake_indexing.index_repository.return_value = {"chunks_indexed": 20, "batches": 1}

    from app.api.v1 import repositories as repo_api

    monkeypatch.setattr(repo_api, "github_service", fake_github)
    monkeypatch.setattr(repo_api, "clone_service", fake_clone)
    monkeypatch.setattr(repo_api, "indexing_service", fake_indexing)

    headers = _auth_headers(
        github_user_id="user_priv_1",
        username="carol",
        email="carol@example.com",
        extra={"X-GitHub-Access-Token": "ghp_carolOAuthToken"},
    )

    resp = client.post(
        "/api/v1/repositories/public",
        json={"url": "https://github.com/carol/carol-private"},
        headers=headers,
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["repository"]["visibility"] == "private"

    # Verify token forwarded
    fake_github.get_public_repository.assert_called_once_with(
        "https://github.com/carol/carol-private",
        auth_token="ghp_carolOAuthToken",
    )
    fake_clone.clone_repository.assert_called_once_with(
        clone_url="https://github.com/carol/carol-private.git",
        repository_name="carol-private",
        auth_token="ghp_carolOAuthToken",
        storage_identity=88801,
    )

    # Verify DB record stored is_private = True
    connected = db.query(ConnectedRepository).filter(ConnectedRepository.user_id == user.id).first()
    assert connected is not None
    assert connected.is_private is True
    assert connected.is_active is True


def test_private_repository_chat_multi_user_isolation(private_repo_env, monkeypatch):
    client, db = private_repo_env

    # User 1: Dave (owns private-service)
    dave = User(github_user_id="dave_id", github_username="dave", email="dave@example.com")
    db.add(dave)
    db.commit()
    db.refresh(dave)

    dave_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=dave.id,
        github_repo_id=7701,
        name="private-service",
        full_name="dave/private-service",
        is_private=True,
        is_active=True,
        default_branch="main",
        html_url="https://github.com/dave/private-service",
    )
    db.add(dave_repo)

    # User 2: Eve (no access to dave's repo)
    eve = User(github_user_id="eve_id", github_username="eve", email="eve@example.com")
    db.add(eve)
    db.commit()
    db.refresh(eve)

    eve_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=eve.id,
        github_repo_id=7702,
        name="eve-app",
        full_name="eve/eve-app",
        is_private=False,
        is_active=True,
        default_branch="main",
        html_url="https://github.com/eve/eve-app",
    )
    db.add(eve_repo)
    db.commit()

    fake_rag = MagicMock()
    fake_rag.ask.return_value = {
        "answer": "Dave's private architecture answer.",
        "context_used": 1,
        "sources": [{"file_path": "security.py", "lines": [1, 10], "language": "python"}],
    }

    from app.api.v1 import chat as chat_api
    monkeypatch.setattr(chat_api, "rag_service", fake_rag)

    # 1. Dave queries his private repository -> Allowed
    dave_headers = _auth_headers(
        github_user_id="dave_id",
        username="dave",
        email="dave@example.com",
    )
    resp1 = client.post(
        "/api/v1/chat",
        json={"repository_name": "dave/private-service", "question": "What secrets are kept?"},
        headers=dave_headers,
    )
    assert resp1.status_code == 200
    assert resp1.json()["answer"] == "Dave's private architecture answer."

    # 2. Eve tries to query Dave's private repository -> Anti-enumeration 404
    eve_headers = _auth_headers(
        github_user_id="eve_id",
        username="eve",
        email="eve@example.com",
    )
    resp2 = client.post(
        "/api/v1/chat",
        json={"repository_name": "dave/private-service", "question": "Show me secrets"},
        headers=eve_headers,
    )
    assert resp2.status_code == 404
    assert "No active connected repository" in resp2.json()["detail"]


def test_one_active_repo_per_user_database_constraint(private_repo_env):
    _, db = private_repo_env

    user = User(github_user_id="frank_id", github_username="frank", email="frank@example.com")
    db.add(user)
    db.commit()
    db.refresh(user)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=6601,
        name="repo-1",
        full_name="frank/repo-1",
        is_active=True,
        default_branch="main",
        html_url="https://github.com/frank/repo-1",
    )
    db.add(repo1)
    db.commit()

    # Attempting to add another active repository for the same user
    # must violate the uq_one_active_repo_per_user partial index constraint
    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=6602,
        name="repo-2",
        full_name="frank/repo-2",
        is_active=True,
        default_branch="main",
        html_url="https://github.com/frank/repo-2",
    )
    db.add(repo2)
    with pytest.raises(Exception):
        db.commit()
    db.rollback()


def test_api_connect_private_repo_unauthenticated_fails(private_repo_env):
    client, _ = private_repo_env

    # An anonymous caller without user identity or session assertion
    headers = {
        "X-GitHub-Access-Token": "ghp_someToken",
    }
    resp = client.post(
        "/api/v1/repositories/public",
        json={"url": "https://github.com/company/secret-vault"},
        headers=headers,
    )
    assert resp.status_code == 401
    assert "Authentication required" in resp.json()["detail"]


def test_clone_service_cleans_up_failed_or_corrupt_destination(tmp_path, monkeypatch):
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    # 1. Test corrupt destination without .git cleaned up before clone
    broken_url = "https://github.com/org/broken-repo.git"
    corrupt_dir = service.get_repository_directory("broken-repo", clone_url=broken_url)
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "junk.txt").write_text("corrupted", encoding="utf-8")

    def mock_clone_success(url, to_path, **kwargs):
        (Path(to_path) / ".git").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", mock_clone_success)
    service.clone_repository(
        clone_url=broken_url,
        repository_name="broken-repo",
    )
    assert (corrupt_dir / ".git").exists()

    # 2. Test failure during clone deletes newly created destination
    fail_url = "https://github.com/org/fail-repo.git"
    fail_dir = service.get_repository_directory("fail-repo", clone_url=fail_url)

    def mock_clone_fail(url, to_path, **kwargs):
        Path(to_path).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("Network dropped mid-clone")

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", mock_clone_fail)
    with pytest.raises(RuntimeError, match="Network dropped"):
        service.clone_repository(
            clone_url=fail_url,
            repository_name="fail-repo",
        )
    assert not fail_dir.exists()
