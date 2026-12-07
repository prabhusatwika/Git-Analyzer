import collections
import logging
import threading
import time
from collections.abc import Callable

from fastapi import HTTPException, Request, Response, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.core.auth import verify_user_identity_assertion
from app.core.config import settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    In-memory sliding-window rate limiter per client IP or user identity.
    """

    def __init__(self):
        self._requests: dict[str, collections.deque[float]] = collections.defaultdict(
            collections.deque
        )
        self._lock = threading.Lock()
        self._ops_since_cleanup = 0

    def is_allowed(self, key: str, max_requests: int, window_seconds: float = 60.0) -> bool:
        now = time.monotonic()
        window_start = now - window_seconds

        with self._lock:
            q = self._requests[key]
            # Prune timestamps older than sliding window
            while q and q[0] < window_start:
                q.popleft()

            if len(q) >= max_requests:
                return False

            q.append(now)

            # Periodic cleanup of expired keys to guarantee bounded memory
            self._ops_since_cleanup += 1
            if self._ops_since_cleanup >= 500:
                self._ops_since_cleanup = 0
                stale_keys = [
                    k for k, dq in self._requests.items() if not dq or dq[-1] < window_start
                ]
                for k in stale_keys:
                    self._requests.pop(k, None)

            return True

    def clear(self) -> None:
        with self._lock:
            self._requests.clear()
            self._ops_since_cleanup = 0


limiter = RateLimiter()


class RateLimitMiddleware(BaseHTTPMiddleware):
    @staticmethod
    def _client_key(request: Request) -> str:
        """Uses verified assertion subjects; all invalid/anonymous traffic uses peer IP.

        X-Forwarded-For is deliberately ignored because this application has no trusted
        proxy allowlist. Deployments behind a proxy must configure network-level client
        isolation or add a trusted-proxy policy before consuming forwarded addresses.
        """
        client_ip = request.client.host if request.client else "unknown"
        assertion = request.headers.get("X-User-Identity-Assertion")
        if assertion:
            try:
                payload = verify_user_identity_assertion(assertion)
                github_user_id = request.headers.get("X-GitHub-User-Id")
                if github_user_id and github_user_id.strip() != payload["sub"]:
                    return f"ip:{client_ip}"
                return f"user:{payload['sub']}"
            except (HTTPException, KeyError, TypeError):
                pass
        return f"ip:{client_ip}"

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if (
            not getattr(settings, "RATE_LIMIT_ENABLED", True)
            or getattr(settings, "ENVIRONMENT", "").lower() in {"testing", "test"}
        ):
            return await call_next(request)

        path = request.url.path
        # Exclude documentation and health check endpoints
        if path in {"/health", "/api/v1/health/ready", "/docs", "/redoc", "/openapi.json"}:
            return await call_next(request)

        client_key = self._client_key(request)

        # Rate limit indexing specifically
        indexing_path = f"{settings.API_V1_PREFIX.rstrip('/')}/repositories/public"
        if path == indexing_path and request.method == "POST":
            indexing_limit = getattr(settings, "RATE_LIMIT_INDEXING_PER_MINUTE", 10)
            if not limiter.is_allowed(f"index:{client_key}", indexing_limit, 60.0):
                logger.warning("Rate limit exceeded for repository indexing.")
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "detail": (
                            "Rate limit exceeded for repository connection. "
                            "Please wait before retrying."
                        )
                    },
                    headers={"Retry-After": "60"},
                )

        # General API rate limit
        general_limit = getattr(settings, "RATE_LIMIT_PER_MINUTE", 120)
        if not limiter.is_allowed(f"general:{client_key}", general_limit, 60.0):
            logger.warning("Rate limit exceeded for general API.")
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Too many requests. Please slow down."},
                headers={"Retry-After": "60"},
            )

        return await call_next(request)
