import uuid
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1 import search as search_api
from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.models.connected_repository import ConnectedRepository
from app.models.user import User


@pytest.fixture
def search_tenant_env(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = Session()

    internal_secret = "search-test-internal-secret"
    assertion_secret = "search-test-assertion-secret"
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", internal_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr("app.main.init_db", lambda: None)

    alice = User(
        github_user_id="search-alice",
        github_username="alice",
        email="alice@example.com",
    )
    bob = User(
        github_user_id="search-bob",
        github_username="bob",
        email="bob@example.com",
    )
    db.add_all([alice, bob])
    db.flush()

    alice_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=alice.id,
        github_repo_id=81001,
        name="shared",
        full_name="alice/shared",
        is_private=True,
        default_branch="main",
        html_url="https://github.com/alice/shared",
    )
    bob_repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=bob.id,
        github_repo_id=81002,
        name="shared",
        full_name="bob/shared",
        is_private=True,
        default_branch="main",
        html_url="https://github.com/bob/shared",
    )
    db.add_all([alice_repo, bob_repo])
    db.commit()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    def headers_for(user_id: str) -> dict[str, str]:
        assertion = create_user_identity_assertion(
            github_user_id=user_id,
            secret=assertion_secret,
        )
        return {
            "Authorization": f"Bearer {internal_secret}",
            "X-User-Identity-Assertion": assertion,
        }

    original_service = search_api.service
    search_api.service = MagicMock()
    with TestClient(app) as client:
        yield {
            "client": client,
            "db": db,
            "alice": alice,
            "bob": bob,
            "alice_repo": alice_repo,
            "bob_repo": bob_repo,
            "headers_for": headers_for,
            "service": search_api.service,
        }
    search_api.service = original_service
    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _mixed_search_results():
    return {
        "documents": [["authorized source", "foreign tenant source"]],
        "metadatas": [
            [
                {
                    "repository_id": "alice/shared",
                    "file_path": "src/alice.py",
                    "language": "python",
                },
                {
                    "repository_id": "bob/shared",
                    "file_path": "src/bob.py",
                    "language": "python",
                },
            ]
        ],
        "distances": [[0.1, 0.2]],
    }


def test_search_rejects_anonymous_and_debug_route_is_absent(search_tenant_env):
    client = search_tenant_env["client"]

    response = client.post(
        "/api/v1/search",
        json={"repository_name": "alice/shared", "query": "source"},
    )
    assert response.status_code == 401

    debug_response = client.get("/api/v1/search/debug/alice/shared")
    assert debug_response.status_code == 404


def test_search_authorizes_by_owner_scopes_retrieval_and_filters_foreign_results(
    search_tenant_env,
):
    client = search_tenant_env["client"]
    alice_repo = search_tenant_env["alice_repo"]
    bob_repo = search_tenant_env["bob_repo"]
    service = search_tenant_env["service"]
    service.search.return_value = _mixed_search_results()

    alice_response = client.post(
        "/api/v1/search",
        headers=search_tenant_env["headers_for"]("search-alice"),
        json={
            "repository_name": "shared",
            "query": "source",
            # Unknown request fields are ignored by the schema and must not set scope.
            "repository_id": str(bob_repo.id),
        },
    )
    assert alice_response.status_code == 200
    alice_results = alice_response.json()["results"]
    assert [item["content"] for item in alice_results] == ["authorized source"]
    service.search.assert_called_once_with(
        repository_name=alice_repo.full_name,
        query="source",
        repository_id=alice_repo.full_name,
    )

    service.search.reset_mock()
    service.search.return_value = {
        **_mixed_search_results(),
        "documents": [["foreign tenant source", "authorized source"]],
        "metadatas": [
            [
                _mixed_search_results()["metadatas"][0][1],
                _mixed_search_results()["metadatas"][0][0],
            ]
        ],
        "distances": [[0.1, 0.2]],
    }
    bob_response = client.post(
        "/api/v1/search",
        headers=search_tenant_env["headers_for"]("search-bob"),
        json={"repository_name": "shared", "query": "source"},
    )
    assert bob_response.status_code == 200
    assert [item["content"] for item in bob_response.json()["results"]] == ["foreign tenant source"]
    service.search.assert_called_once_with(
        repository_name=bob_repo.full_name,
        query="source",
        repository_id=bob_repo.full_name,
    )


def test_search_rejects_foreign_repository_name_without_leaking_existence(search_tenant_env):
    client = search_tenant_env["client"]
    service = search_tenant_env["service"]

    response = client.post(
        "/api/v1/search",
        headers=search_tenant_env["headers_for"]("search-bob"),
        json={"repository_name": "alice/shared", "query": "source"},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Repository not found."
    service.search.assert_not_called()
