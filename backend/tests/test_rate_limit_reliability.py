import time

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.auth import create_user_identity_assertion
from app.core.config import Settings, settings
from app.core.rate_limit import RateLimiter, RateLimitMiddleware, limiter
from app.main import app


def _request(headers: dict[str, str] | None = None, client_ip: str = "192.0.2.10") -> Request:
    encoded_headers = [
        (key.lower().encode(), value.encode()) for key, value in (headers or {}).items()
    ]
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/example",
            "raw_path": b"/api/v1/example",
            "query_string": b"",
            "headers": encoded_headers,
            "client": (client_ip, 12345),
            "server": ("testserver", 80),
        }
    )


def test_authenticated_rate_limit_key_uses_verified_subject_not_token_prefix(monkeypatch):
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", "rate-test-secret")
    first = create_user_identity_assertion("stable-user", secret="rate-test-secret")
    refreshed = create_user_identity_assertion(
        "stable-user", secret="rate-test-secret", issued_at=int(time.time()) + 1
    )

    key_a = RateLimitMiddleware._client_key(_request({"X-User-Identity-Assertion": first}))
    key_b = RateLimitMiddleware._client_key(
        _request({"X-User-Identity-Assertion": refreshed})
    )

    assert key_a == key_b == "user:stable-user"


def test_unsigned_identity_and_forwarded_ip_headers_cannot_change_anonymous_key():
    first = RateLimitMiddleware._client_key(
        _request(
            {
                "X-GitHub-User-Id": "attacker-a",
                "X-Forwarded-For": "198.51.100.1",
                "X-User-Identity-Assertion": "forged-a",
            }
        )
    )
    second = RateLimitMiddleware._client_key(
        _request(
            {
                "X-GitHub-User-Id": "attacker-b",
                "X-Forwarded-For": "198.51.100.2",
                "X-User-Identity-Assertion": "forged-b",
            }
        )
    )

    assert first == second == "ip:192.0.2.10"


def test_mismatched_unsigned_identity_header_falls_back_to_peer_ip(monkeypatch):
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", "rate-test-secret")
    token = create_user_identity_assertion("verified-user", secret="rate-test-secret")
    key = RateLimitMiddleware._client_key(
        _request(
            {
                "X-User-Identity-Assertion": token,
                "X-GitHub-User-Id": "spoofed-user",
            }
        )
    )

    assert key == "ip:192.0.2.10"


def test_rate_limit_counters_are_process_local():
    first_process = RateLimiter()
    second_process = RateLimiter()

    assert first_process.is_allowed("ip:192.0.2.10", max_requests=1)
    assert not first_process.is_allowed("ip:192.0.2.10", max_requests=1)
    assert second_process.is_allowed("ip:192.0.2.10", max_requests=1)


def test_verified_user_limit_is_stable_across_assertion_refreshes(monkeypatch):
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", "rate-test-secret")
    limiter = RateLimiter()
    first = create_user_identity_assertion("one-user", secret="rate-test-secret")
    refreshed = create_user_identity_assertion(
        "one-user", secret="rate-test-secret", issued_at=int(time.time()) + 1
    )
    key_one = RateLimitMiddleware._client_key(_request({"X-User-Identity-Assertion": first}))
    key_two = RateLimitMiddleware._client_key(
        _request({"X-User-Identity-Assertion": refreshed})
    )

    assert limiter.is_allowed(key_one, max_requests=1)
    assert not limiter.is_allowed(key_two, max_requests=1)


def test_nonpositive_operational_limits_are_rejected():
    for field in (
        "MAX_CONCURRENT_INDEXING_JOBS",
        "RATE_LIMIT_PER_MINUTE",
        "RATE_LIMIT_INDEXING_PER_MINUTE",
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, ENVIRONMENT="testing", **{field: 0})


def test_rate_limiter_covers_general_and_indexing_routes_but_exempts_health(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 100)
    monkeypatch.setattr(settings, "RATE_LIMIT_INDEXING_PER_MINUTE", 1)
    limiter.clear()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/not-a-route").status_code == 404
        assert client.get("/api/v1/not-a-route").status_code == 404

        body = {"url": "https://github.com/example/repository"}
        first = client.post("/api/v1/repositories/public", json=body)
        second = client.post("/api/v1/repositories/public", json=body)
        assert first.status_code == 401
        assert second.status_code == 429
        assert second.json() == {
            "detail": "Rate limit exceeded for repository connection. Please wait before retrying."
        }
    limiter.clear()
