import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.analysis import graph_service
from app.core.auth import _base64url_encode, create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.architecture import construct_github_blob_url
from app.services.architecture.graph_service import ArchitectureGraphService
from app.services.repository.clone_service import repository_storage_path

sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


@pytest.fixture
def test_env(monkeypatch, tmp_path):
    service_secret = "super-secret-service-key-123"
    assertion_secret = "super-secret-user-assertion-key-456"
    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", service_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    # Configure storage root to tmp_path for path isolation tests
    monkeypatch.setattr(graph_service, "storage_root", tmp_path)

    Base.metadata.create_all(bind=sqlite_engine)
    db = TestingSessionLocal()

    # User 1 with repo 1
    user1 = User(
        github_user_id="user-1",
        github_username="alice",
        email="alice@example.com",
    )
    db.add(user1)
    db.commit()
    db.refresh(user1)

    repo1 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user1.id,
        github_repo_id=1001,
        name="alice-repo",
        full_name="alice/alice-repo",
        default_branch="main",
        html_url="https://github.com/alice/alice-repo",
    )
    db.add(repo1)

    # User 2 with repo 2
    user2 = User(
        github_user_id="user-2",
        github_username="bob",
        email="bob@example.com",
    )
    db.add(user2)
    db.commit()
    db.refresh(user2)

    repo2 = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user2.id,
        github_repo_id=1002,
        name="bob-repo",
        full_name="bob/bob-repo",
        default_branch="main",
        html_url="https://github.com/bob/bob-repo",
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

    # Create dummy local files for repo1 in tmp_path
    repo1_dir = repository_storage_path(
        tmp_path,
        repo1.name,
        f"github-repository-id:{repo1.github_repo_id}",
    )
    repo1_dir.mkdir(parents=True)
    (repo1_dir / "main.py").write_text("from app.models import User\nimport os\n", encoding="utf-8")
    app_dir = repo1_dir / "app"
    app_dir.mkdir()
    (app_dir / "models.py").write_text("class User:\n    pass\n", encoding="utf-8")
    (repo1_dir / "requirements.txt").write_text("fastapi==0.100.0\n", encoding="utf-8")

    # Create bob-repo dir in tmp_path
    repo2_dir = repository_storage_path(
        tmp_path,
        repo2.name,
        f"github-repository-id:{repo2.github_repo_id}",
    )
    repo2_dir.mkdir(parents=True)
    (repo2_dir / "index.js").write_text("console.log('bob');", encoding="utf-8")

    client = TestClient(app)

    yield {
        "client": client,
        "db": db,
        "secret": service_secret,
        "service_secret": service_secret,
        "assertion_secret": assertion_secret,
        "user1": user1,
        "repo1": repo1,
        "user2": user2,
        "repo2": repo2,
        "repo1_dir": str(repo1_dir),
        "repo2_dir": str(repo2_dir),
        "tmp_path": tmp_path,
    }

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=sqlite_engine)


def _auth_headers(
    user_id: str,
    secret: str | None = None,
    service_secret: str | None = None,
    assertion_secret: str | None = None,
    **kwargs,
) -> dict[str, str]:
    svc_secret = service_secret or secret or "super-secret-service-key-123"
    asr_secret = assertion_secret or "super-secret-user-assertion-key-456"
    assertion = create_user_identity_assertion(
        github_user_id=user_id,
        secret=asr_secret,
        **kwargs,
    )
    return {
        "Authorization": f"Bearer {svc_secret}",
        "X-User-Identity-Assertion": assertion,
        "X-GitHub-User-Id": user_id,
    }


# =====================================================================
# 1. Authentication and Trusted Identity Tests
# =====================================================================


def test_internal_secret_missing_fails_closed(test_env, monkeypatch):
    """When INTERNAL_API_SECRET is unset or empty, requests must fail closed with 401."""
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", "")
    client = test_env["client"]
    repo1 = test_env["repo1"]

    headers = _auth_headers("user-1")
    resp = client.get(f"/api/v1/analysis/architecture/{repo1.id}/status", headers=headers)
    assert resp.status_code == 401
    assert "not configured" in resp.json()["detail"]


def test_missing_or_invalid_internal_service_secret(test_env):
    """Missing or incorrect bearer secret fails with 401."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    valid_assertion = create_user_identity_assertion("user-1", secret=test_env["assertion_secret"])

    # Missing Authorization header
    resp1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={"X-User-Identity-Assertion": valid_assertion},
    )
    assert resp1.status_code == 401

    # Wrong secret in Authorization header
    resp2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": "Bearer wrong-secret",
            "X-User-Identity-Assertion": valid_assertion,
        },
    )
    assert resp2.status_code == 401


def test_service_secret_cannot_sign_valid_identity_assertion(test_env):
    """An identity assertion signed with INTERNAL_API_SECRET must fail verification."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    # Signed with service secret instead of assertion secret
    bad_assertion = create_user_identity_assertion("user-1", secret=test_env["service_secret"])
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": bad_assertion,
        },
    )
    assert resp.status_code == 401
    assert "Invalid identity assertion signature" in resp.json()["detail"]


def test_assertion_secret_alone_cannot_authenticate_service_layer(test_env):
    """Using USER_IDENTITY_ASSERTION_SECRET in Authorization header must fail service auth."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    valid_assertion = create_user_identity_assertion("user-1", secret=test_env["assertion_secret"])
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['assertion_secret']}",
            "X-User-Identity-Assertion": valid_assertion,
        },
    )
    assert resp.status_code == 401
    assert "Invalid internal service secret" in resp.json()["detail"]


def test_user_identity_assertion_secret_missing_fails_closed(test_env, monkeypatch):
    """When USER_IDENTITY_ASSERTION_SECRET is unset or empty, requests must fail closed with 401."""
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", "")
    client = test_env["client"]
    repo1 = test_env["repo1"]
    assertion = create_user_identity_assertion("user-1", secret=test_env["assertion_secret"])
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": assertion,
        },
    )
    assert resp.status_code == 401
    assert "not configured" in resp.json()["detail"]


def test_strict_assertion_algorithm_enforcement(test_env):
    """Assertion headers with non-HS256 algorithm (e.g. 'none' or 'RS256') are rejected."""
    client = test_env["client"]
    repo1 = test_env["repo1"]

    now = int(time.time())
    for bad_alg in ["none", "RS256", "HS512"]:
        header = {"alg": bad_alg, "typ": "JWT"}
        payload = {"sub": "user-1", "iat": now, "exp": now + 300}
        h_b64 = _base64url_encode(json.dumps(header).encode())
        p_b64 = _base64url_encode(json.dumps(payload).encode())
        token = f"{h_b64}.{p_b64}.invalidsig"

        resp = client.get(
            f"/api/v1/analysis/architecture/{repo1.id}/status",
            headers={
                "Authorization": f"Bearer {test_env['service_secret']}",
                "X-User-Identity-Assertion": token,
            },
        )
        assert resp.status_code == 401
        assert "algorithm" in resp.json()["detail"] or "signature" in resp.json()["detail"]


def test_strict_assertion_claim_types(test_env):
    """Strict claim validation: rejects boolean, non-finite timestamps, invalid ranges, lifetime."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    sec = test_env["assertion_secret"]

    def _make_token(payload_dict):
        h_b64 = _base64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        p_b64 = _base64url_encode(json.dumps(payload_dict).encode())
        sig = hmac.new(sec.encode(), f"{h_b64}.{p_b64}".encode(), hashlib.sha256).digest()
        sig_b64 = _base64url_encode(sig)
        return f"{h_b64}.{p_b64}.{sig_b64}"

    def _get_status(token):
        return client.get(
            f"/api/v1/analysis/architecture/{repo1.id}/status",
            headers={
                "Authorization": f"Bearer {test_env['service_secret']}",
                "X-User-Identity-Assertion": token,
            },
        )

    now = int(time.time())

    # 1. Boolean iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": True, "exp": now + 300}))
    assert resp.status_code == 401
    assert "issued-at timestamp" in resp.json()["detail"]

    # 2. Boolean exp
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": False}))
    assert resp.status_code == 401
    assert "expiration timestamp" in resp.json()["detail"]

    # 3. NaN iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": float("nan"), "exp": now + 300}))
    assert resp.status_code == 401
    assert "issued-at timestamp" in resp.json()["detail"]

    # 4. NaN exp
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": float("nan")}))
    assert resp.status_code == 401
    assert "expiration timestamp" in resp.json()["detail"]

    # 5. Positive infinity iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": float("inf"), "exp": now + 300}))
    assert resp.status_code == 401
    assert "issued-at timestamp" in resp.json()["detail"]

    # 6. Positive infinity exp
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": float("inf")}))
    assert resp.status_code == 401
    assert "expiration timestamp" in resp.json()["detail"]

    # 7. Negative infinity iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": float("-inf"), "exp": now + 300}))
    assert resp.status_code == 401
    assert "issued-at timestamp" in resp.json()["detail"]

    # 8. Negative infinity exp
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": float("-inf")}))
    assert resp.status_code == 401
    assert "expiration timestamp" in resp.json()["detail"]

    # 9. exp equal to iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": now}))
    assert resp.status_code == 401
    assert "strictly after" in resp.json()["detail"]

    # 10. exp earlier than iat
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": now - 100}))
    assert resp.status_code == 401
    assert "strictly after" in resp.json()["detail"]

    # 11. Empty sub
    resp = _get_status(_make_token({"sub": "   ", "iat": now, "exp": now + 300}))
    assert resp.status_code == 401
    assert "subject identifier" in resp.json()["detail"]

    # 12. Excessive lifetime measured from iat (> 86400s)
    resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": now + 86401}))
    assert resp.status_code == 401
    assert "threshold" in resp.json()["detail"]

    # 13. Existing valid assertion behavior
    valid_resp = _get_status(_make_token({"sub": "user-1", "iat": now, "exp": now + 300}))
    assert valid_resp.status_code == 200


def test_valid_service_secret_with_missing_identity_assertion(test_env):
    """Valid service secret alone without verifiable identity assertion fails closed."""
    client = test_env["client"]
    repo1 = test_env["repo1"]

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-GitHub-User-Id": "user-1",
        },
    )
    assert resp.status_code == 401
    assert "Missing verifiable user identity assertion" in resp.json()["detail"]


def test_valid_service_secret_with_forged_or_tampered_assertion(test_env):
    """Assertions signed with wrong secret or tampered payloads fail with 401."""
    client = test_env["client"]
    repo1 = test_env["repo1"]

    # Assertion signed with an attacker's private key
    forged_assertion = create_user_identity_assertion("user-1", secret="attacker-secret")
    resp1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": forged_assertion,
        },
    )
    assert resp1.status_code == 401
    assert "Invalid identity assertion signature" in resp1.json()["detail"]

    # Malformed token
    resp2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": "not.a.valid.jwt.token",
        },
    )
    assert resp2.status_code == 401


def test_client_provided_identity_header_spoofing_rejected(test_env):
    """Client header X-GitHub-User-Id cannot contradict verified assertion."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    # Assertion is for user-1, but client tries to claim user-2
    assertion = create_user_identity_assertion("user-1", secret=test_env["assertion_secret"])

    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": assertion,
            "X-GitHub-User-Id": "user-2",  # Spoofed header
        },
    )
    assert resp.status_code == 401
    assert "does not match verified assertion" in resp.json()["detail"]


def test_expired_or_future_identity_assertion_rejected(test_env):
    """Expired assertion tokens or tokens dated in the future fail with 401."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    now = int(time.time())

    # 1. Legitimately expired token (issued in the past, exp is after iat, but in the past)
    expired_token = create_user_identity_assertion(
        "user-1",
        secret=test_env["assertion_secret"],
        issued_at=now - 600,
        expires_in=300,
    )
    resp1 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": expired_token,
        },
    )
    assert resp1.status_code == 401
    assert "expired" in resp1.json()["detail"]

    # 2. Token issued in the future (iat > now + 60)
    future_token = create_user_identity_assertion(
        "user-1",
        secret=test_env["assertion_secret"],
        issued_at=now + 120,
        expires_in=300,
    )
    resp2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers={
            "Authorization": f"Bearer {test_env['service_secret']}",
            "X-User-Identity-Assertion": future_token,
        },
    )
    assert resp2.status_code == 401
    assert "future" in resp2.json()["detail"]


def test_strict_repository_isolation_rejects_cross_user_access(test_env):
    """User 2 must not be able to access or analyze User 1's repository (403 Forbidden)."""
    client = test_env["client"]
    repo1 = test_env["repo1"]

    # Authenticate as User 2
    headers = _auth_headers("user-2", test_env["secret"])
    resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers=headers,
    )
    assert resp.status_code == 403
    assert "Access denied" in resp.json()["detail"]


def test_client_request_routes_require_auth_ownership_and_tenant_scope(test_env):
    """Client-request evidence and route matches remain repository-owner scoped."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    repo2 = test_env["repo2"]
    db = test_env["db"]
    flow_service = graph_service.execution_flow_service

    repo_files = {
        repo1.id: {
            "frontend/client.ts": 'export function load() { return fetch("/api/alice"); }',
            "backend/routes.py": '@app.get("/api/alice")\ndef list_alice(): return []',
        },
        repo2.id: {
            "frontend/client.ts": 'export function load() { return fetch("/api/bob"); }',
            "backend/routes.py": '@app.get("/api/bob")\ndef list_bob(): return []',
        },
    }
    for repo, commit in ((repo1, "client-requests-a"), (repo2, "client-requests-b")):
        files = repo_files[repo.id]
        graph = graph_service.build_graph_from_files(
            files_dict=files,
            repository_id=repo.id,
            commit_hash=commit,
            db=db,
        )
        flow_service.build_index_from_files(
            repository_id=repo.id,
            graph_id=graph.id,
            files_dict=files,
        )

    requests_url = f"/api/v1/analysis/architecture/{repo1.id}/execution/client-requests"
    matches_url = f"/api/v1/analysis/architecture/{repo1.id}/execution/client-route-matches"

    anonymous = client.get(requests_url)
    assert anonymous.status_code == 401

    owner2_headers = _auth_headers("user-2", test_env["secret"])
    forbidden_requests = client.get(requests_url, headers=owner2_headers)
    forbidden_matches = client.get(matches_url, headers=owner2_headers)
    assert forbidden_requests.status_code == 403
    assert forbidden_matches.status_code == 403

    owner1_headers = _auth_headers("user-1", test_env["secret"])
    requests_response = client.get(requests_url, headers=owner1_headers)
    matches_response = client.get(matches_url, headers=owner1_headers)
    assert requests_response.status_code == 200
    assert matches_response.status_code == 200

    request_records = requests_response.json()["client_requests"]
    match_records = matches_response.json()["matches"]
    assert len(request_records) == 1
    assert {record["repository_id"] for record in request_records} == {str(repo1.id)}
    assert len(match_records) == 1
    assert {record["repository_id"] for record in match_records} == {str(repo1.id)}
    assert match_records[0]["client_url"] == "/api/alice"
    assert match_records[0]["backend_source_file"] == "backend/routes.py"

    owner2_requests = client.get(
        f"/api/v1/analysis/architecture/{repo2.id}/execution/client-requests",
        headers=owner2_headers,
    )
    assert owner2_requests.status_code == 200
    owner2_records = owner2_requests.json()["client_requests"]
    assert len(owner2_records) == 1
    assert {record["repository_id"] for record in owner2_records} == {str(repo2.id)}
    assert all(record["resolved_url"] == "/api/bob" for record in owner2_records)


# =====================================================================
# 2. Repository Path Isolation Tests
# =====================================================================


def test_path_isolation_rejects_traversal(test_env):
    """Path traversal attempts (e.g. ../) must be rejected with 400 Bad Request."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    headers = _auth_headers("user-1", test_env["secret"])

    traversal_path = f"{test_env['repo1_dir']}/../../etc"
    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": traversal_path},
    )
    assert resp.status_code == 400
    assert "traversal rejected" in resp.json()["detail"]


def test_path_isolation_rejects_external_directory(test_env):
    """External absolute paths outside the configured storage root are rejected with 400."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    headers = _auth_headers("user-1", test_env["secret"])

    external_path = "C:\\Windows" if time.tzname[0] == "UTC" else "/tmp"
    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": external_path},
    )
    assert resp.status_code == 400
    assert "traversal rejected" in resp.json()["detail"]


def test_path_isolation_rejects_another_repository_directory(test_env):
    """Attempting to scan another repository's clone directory is rejected with 400."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    headers = _auth_headers("user-1", test_env["secret"])

    # Attempt to point to bob-repo while analyzing alice-repo
    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": test_env["repo2_dir"]},
    )
    assert resp.status_code == 400
    assert "isolation violation" in resp.json()["detail"]


def test_path_isolation_missing_directory_returns_clean_404(test_env):
    """Non-existent directory returns clean 404 without leaking server filesystem path."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    headers = _auth_headers("user-1", test_env["secret"])

    non_existent = str(Path(test_env["repo1_dir"]) / "missing_subdir")
    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": non_existent},
    )
    assert resp.status_code == 400 or resp.status_code == 404
    # Ensure sensitive path is not leaked in the message
    detail = resp.json()["detail"]
    assert str(test_env["tmp_path"]) not in detail


def test_default_path_traversal_via_repo_name_rejected(test_env):
    """Malicious repository.name attempting path traversal in default path is rejected."""
    from app.services.architecture.graph_service import ArchitectureGraphService

    service = ArchitectureGraphService(storage_root=test_env["tmp_path"])
    malicious_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=test_env["user1"].id,
        github_repo_id=9999,
        name="../../etc",
        full_name="attacker/evil",
        default_branch="main",
        html_url="https://github.com/attacker/evil",
    )
    with pytest.raises(ValueError, match="Repository path traversal rejected"):
        service.resolve_and_validate_repo_path(malicious_repo)


def test_path_isolation_symlink_escape_rejected(test_env):
    """Symlinks pointing outside the repository storage root must be rejected."""
    service = ArchitectureGraphService(storage_root=test_env["tmp_path"])
    repo1 = test_env["repo1"]

    # Attempt to create a symlink pointing outside storage_root
    target_outside = test_env["tmp_path"].parent
    symlink_path = Path(test_env["repo1_dir"]) / "symlink_escape"
    try:
        os.symlink(target_outside, symlink_path, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation not permitted by OS in test environment: {exc}")

    # Explicit candidate path pointing to escaped directory
    with pytest.raises(ValueError, match="isolation violation"):
        service.resolve_and_validate_repo_path(repo1, candidate_path=symlink_path)


def test_default_path_symlink_escape_rejected_mocked(test_env, monkeypatch):
    """Simulated symlink escape in default clone directory raises ValueError."""
    service = ArchitectureGraphService(storage_root=test_env["tmp_path"])
    repo1 = test_env["repo1"]

    original_resolve = Path.resolve
    outside_dir = test_env["tmp_path"].parent / "escaped_dir"
    expected_repo_dir = repository_storage_path(
        test_env["tmp_path"],
        repo1.name,
        f"github-repository-id:{repo1.github_repo_id}",
    )

    def mock_resolve(self, *args, **kwargs):
        if self == expected_repo_dir:
            return outside_dir
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", mock_resolve)

    with pytest.raises(ValueError, match="Repository path traversal rejected"):
        service.resolve_and_validate_repo_path(repo1)


# =====================================================================
# 3. Commit Identity Correctness Tests
# =====================================================================


def test_branch_name_cannot_masquerade_as_commit_hash(test_env):
    """Branch names like 'main' or 'master' must not be stored in commit_hash."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    repo1_dir = test_env["repo1_dir"]
    headers = _auth_headers("user-1", test_env["secret"])

    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": repo1_dir, "commit_hash": "main"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["commit_hash"] != "main"
    assert data["commit_hash"] == "unknown"


def test_valid_commit_sha_is_preserved(test_env):
    """A valid 40-character hex commit SHA is preserved exactly."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    repo1_dir = test_env["repo1_dir"]
    headers = _auth_headers("user-1", test_env["secret"])
    valid_sha = "0123456789abcdef0123456789abcdef01234567"

    resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": repo1_dir, "commit_hash": valid_sha},
    )
    assert resp.status_code == 200
    assert resp.json()["commit_hash"] == valid_sha


# =====================================================================
# 4. Safe GitHub Source Navigation URL Tests
# =====================================================================


def test_safe_github_blob_url_valid():
    """Valid repository URLs produce well-formed GitHub blob URLs."""
    url = construct_github_blob_url(
        html_url="https://github.com/alice/alice-repo",
        default_branch="main",
        file_path="app/main.py",
        start_line=5,
        end_line=12,
    )
    assert url == "https://github.com/alice/alice-repo/blob/main/app/main.py#L5-L12"

    # Single line
    url_single = construct_github_blob_url(
        html_url="https://github.com/alice/alice-repo",
        default_branch="feature/branch-1",
        file_path="src/index.ts",
        start_line=10,
        end_line=10,
    )
    assert (
        url_single == "https://github.com/alice/alice-repo/blob/feature/branch-1/src/index.ts#L10"
    )


def test_safe_github_blob_url_rejects_adversarial_inputs():
    """Adversarial and invalid parameters are strictly rejected."""
    # Non-HTTPS
    with pytest.raises(ValueError, match="HTTPS GitHub URL"):
        construct_github_blob_url("http://github.com/a/b", "main", "f.py", 1, 1)

    # File scheme
    with pytest.raises(ValueError, match="HTTPS GitHub URL"):
        construct_github_blob_url("file:///etc/passwd", "main", "f.py", 1, 1)

    # Non-GitHub domain
    with pytest.raises(ValueError, match="HTTPS GitHub URL"):
        construct_github_blob_url("https://evil.com/a/b", "main", "f.py", 1, 1)

    # Path traversal in file_path
    with pytest.raises(ValueError, match="Path traversal"):
        construct_github_blob_url("https://github.com/a/b", "main", "../../etc/passwd", 1, 1)

    with pytest.raises(ValueError, match="Path traversal"):
        construct_github_blob_url("https://github.com/a/b", "main", "app/../../secret", 1, 1)

    # Invalid line numbers
    with pytest.raises(ValueError, match="Invalid line range"):
        construct_github_blob_url("https://github.com/a/b", "main", "f.py", 0, 10)

    with pytest.raises(ValueError, match="Invalid line range"):
        construct_github_blob_url("https://github.com/a/b", "main", "f.py", 15, 10)


# =====================================================================
# 5. Full Architecture Endpoints Flow Test
# =====================================================================


def test_full_architecture_lifecycle_endpoints(test_env):
    """Tests complete authenticated end-to-end endpoint flow."""
    client = test_env["client"]
    repo1 = test_env["repo1"]
    repo1_dir = test_env["repo1_dir"]
    headers = _auth_headers("user-1", test_env["secret"])

    # 1. Initial status
    status_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers=headers,
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "not_analyzed"

    # 2. GET active graph before analysis -> 404
    get_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}",
        headers=headers,
    )
    assert get_resp.status_code == 404

    # 3. POST analyze
    valid_sha = "aabbccddeeff00112233445566778899aabbccdd"
    analyze_resp = client.post(
        f"/api/v1/analysis/architecture/{repo1.id}/analyze",
        headers=headers,
        json={"repository_path": repo1_dir, "commit_hash": valid_sha},
    )
    assert analyze_resp.status_code == 200
    analyze_data = analyze_resp.json()
    assert analyze_data["status"] == "active"
    assert analyze_data["commit_hash"] == valid_sha
    assert analyze_data["total_nodes"] > 0
    assert analyze_data["total_edges"] > 0

    # 4. GET status -> active
    status_resp2 = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/status",
        headers=headers,
    )
    assert status_resp2.status_code == 200
    assert status_resp2.json()["status"] == "active"
    assert status_resp2.json()["commit_hash"] == valid_sha

    # 5. GET active graph
    graph_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}",
        headers=headers,
    )
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    assert graph_data["status"] == "active"
    assert len(graph_data["nodes"]) > 0
    assert len(graph_data["edges"]) > 0

    # 6. GET dependencies
    dep_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/dependencies",
        headers=headers,
    )
    assert dep_resp.status_code == 200
    assert dep_resp.json()["total"] > 0

    # 7. GET evidence
    ev_resp = client.get(
        f"/api/v1/analysis/architecture/{repo1.id}/evidence",
        headers=headers,
    )
    assert ev_resp.status_code == 200
    ev_data = ev_resp.json()
    assert ev_data["total"] > 0
    for ev in ev_data["evidence"]:
        nav_url = ev["source_navigation_url"]
        assert nav_url is not None
        assert nav_url.startswith("https://github.com/alice/alice-repo/blob/main/")
        assert "#L" in nav_url
