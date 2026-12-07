import time
import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.auth import create_user_identity_assertion
from app.core.config import Settings, settings
from app.core.database import Base, get_db
from app.main import app
from app.models.user import User

INTERNAL_SECRET = "phase12c-internal-auth-key-a7F93dL5pQ2xR8vB"
ASSERTION_SECRET = "phase12c-identity-sign-key-z4N86cT1mK9wE3hJ"
SUBJECT = "phase12c-auth-user"


@pytest.fixture
def identity_api_env(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = session_factory()
    db.add(
        User(
            id=uuid.uuid4(),
            github_user_id=SUBJECT,
            github_username="verified-user",
            email="verified@example.test",
        )
    )
    db.commit()

    def override_get_db():
        yield db

    monkeypatch.setattr("app.main.init_db", lambda: None)
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", INTERNAL_SECRET)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", ASSERTION_SECRET)
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT", False)
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _signed_headers(*, token: str | None = None) -> dict[str, str]:
    if token is None:
        token = create_user_identity_assertion(
            github_user_id=SUBJECT,
            secret=ASSERTION_SECRET,
        )
    return {
        "Authorization": f"Bearer {INTERNAL_SECRET}",
        "X-User-Identity-Assertion": token,
    }


def test_production_rejects_unsigned_identity_headers(identity_api_env):
    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers={
            "X-GitHub-User-Id": SUBJECT,
        },
    )

    assert response.status_code == 401


def test_production_rejects_missing_assertion(identity_api_env):
    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers={
            "Authorization": f"Bearer {INTERNAL_SECRET}",
        },
    )

    assert response.status_code == 401


def test_production_rejects_invalid_assertion_signature(identity_api_env):
    token = create_user_identity_assertion(github_user_id=SUBJECT, secret="wrong-signing-secret")

    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers=_signed_headers(token=token),
    )

    assert response.status_code == 401


def test_production_rejects_expired_assertion(identity_api_env):
    token = create_user_identity_assertion(
        github_user_id=SUBJECT,
        secret=ASSERTION_SECRET,
        expires_in=1,
        issued_at=int(time.time()) - 10,
    )

    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers=_signed_headers(token=token),
    )

    assert response.status_code == 401


def test_production_accepts_valid_signed_assertion(identity_api_env):
    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers=_signed_headers(),
    )

    assert response.status_code == 200
    assert response.json() is None


@pytest.mark.parametrize("allow_fallback,expected_status", [(False, 401), (True, 200)])
def test_unsigned_identity_fallback_requires_explicit_development_gate(
    identity_api_env, monkeypatch, allow_fallback, expected_status
):
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT", allow_fallback)

    response = identity_api_env.get(
        "/api/v1/repositories/connected",
        headers={"X-GitHub-User-Id": SUBJECT},
    )

    assert response.status_code == expected_status


def test_environment_default_is_production_and_fallback_default_is_disabled(monkeypatch):
    for key in (
        "ENVIRONMENT",
        "DEBUG",
        "ENABLE_DOCS",
        "ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("INTERNAL_API_SECRET", INTERNAL_SECRET)
    monkeypatch.setenv("USER_IDENTITY_ASSERTION_SECRET", ASSERTION_SECRET)

    config = Settings(_env_file=None)

    assert config.ENVIRONMENT == "production"
    assert config.DEBUG is False
    assert config.ENABLE_DOCS is False
    assert config.ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT is False


def test_production_configuration_rejects_missing_secrets(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("INTERNAL_API_SECRET", raising=False)
    monkeypatch.delenv("USER_IDENTITY_ASSERTION_SECRET", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "values",
    [
        {"INTERNAL_API_SECRET": ""},
        {"USER_IDENTITY_ASSERTION_SECRET": ""},
        {"INTERNAL_API_SECRET": "change-me-in-production"},
        {"USER_IDENTITY_ASSERTION_SECRET": "example-placeholder-secret"},
        {"INTERNAL_API_SECRET": "a" * 48},
        {"INTERNAL_API_SECRET": ASSERTION_SECRET},
        {"DEBUG": True},
        {"ENABLE_DOCS": True},
        {"ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT": True},
    ],
)
def test_production_configuration_rejects_unsafe_values(values):
    config = {
        "_env_file": None,
        "ENVIRONMENT": "production",
        "INTERNAL_API_SECRET": INTERNAL_SECRET,
        "USER_IDENTITY_ASSERTION_SECRET": ASSERTION_SECRET,
    }
    config.update(values)

    with pytest.raises(ValidationError):
        Settings(**config)


def test_development_fallback_setting_parses_explicit_environment_values(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT", "true")

    config = Settings(_env_file=None)

    assert config.ENVIRONMENT == "development"
    assert config.ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT is True
