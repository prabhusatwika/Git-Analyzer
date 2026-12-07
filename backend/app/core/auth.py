import base64
import hashlib
import hmac
import json
import math
import secrets
import time
import uuid
from typing import Any

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.connected_repository import ConnectedRepository
from app.models.user import User


def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _base64url_decode(segment: str) -> bytes:
    rem = len(segment) % 4
    if rem > 0:
        segment += "=" * (4 - rem)
    return base64.urlsafe_b64decode(segment.encode("utf-8"))


def create_user_identity_assertion(
    github_user_id: str,
    username: str = "",
    email: str | None = None,
    secret: str | None = None,
    expires_in: int = 300,
    issued_at: int | None = None,
) -> str:
    """
    Creates a cryptographically signed, short-lived identity assertion token (HMAC-SHA256)
    originating from a verified server-side session (e.g. Next.js BFF).
    """
    signing_secret = secret or settings.USER_IDENTITY_ASSERTION_SECRET
    if not signing_secret:
        raise ValueError(
            "User identity assertion secret must be configured to create identity assertions."
        )

    now = int(time.time()) if issued_at is None else int(issued_at)
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(github_user_id),
        "username": username,
        "email": email,
        "iat": now,
        "exp": now + expires_in,
    }

    header_b64 = _base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode()

    sig = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _base64url_encode(sig)

    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_user_identity_assertion(
    assertion_token: str,
    secret: str | None = None,
) -> dict[str, Any]:
    """
    Verifies the cryptographic signature, structure, and expiration of a user identity assertion.
    Fails closed if the token is missing, expired, tampered with, or malformed.
    """
    signing_secret = secret or settings.USER_IDENTITY_ASSERTION_SECRET
    if not signing_secret or not signing_secret.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User identity assertion secret is not configured.",
        )

    if not assertion_token or not assertion_token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing user identity assertion.",
        )

    parts = assertion_token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed user identity assertion format.",
        )

    header_b64, payload_b64, sig_b64 = parts

    try:
        header_bytes = _base64url_decode(header_b64)
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed user identity assertion header.",
        )

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported or invalid identity assertion algorithm.",
        )

    signing_input = f"{header_b64}.{payload_b64}".encode()
    expected_sig = hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    expected_sig_b64 = _base64url_encode(expected_sig)

    if not secrets.compare_digest(sig_b64, expected_sig_b64):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid identity assertion signature.",
        )

    try:
        payload_bytes = _base64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed user identity assertion payload.",
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid payload structure in identity assertion.",
        )

    now = int(time.time())

    # Subject identifier validation
    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion missing subject identifier.",
        )

    # Issued-at (iat) validation (numeric, non-bool, finite, not excessively in the future)
    iat = payload.get("iat")
    if isinstance(iat, bool) or not isinstance(iat, (int, float)) or not math.isfinite(iat):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion missing or invalid issued-at timestamp.",
        )
    if iat > now + 60:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion issued in the future.",
        )

    # Expiration (exp) validation: numeric, non-bool, finite, strictly after iat, max 24h
    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(exp):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion missing or invalid expiration timestamp.",
        )
    if exp <= iat:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion expiration must be strictly after issued-at timestamp.",
        )
    if now >= exp:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User identity assertion has expired.",
        )
    if (exp - iat) > 86400:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identity assertion lifetime exceeds maximum allowable threshold.",
        )

    return payload


def verify_internal_service_secret(
    authorization: str | None = Header(None, alias="Authorization"),
    x_internal_secret: str | None = Header(None, alias="X-Internal-Secret"),
) -> str:
    """
    Two-tier security Tier 1: Validates the internal service secret between frontend
    and backend. Fails closed if the secret is not configured. Uses constant-time comparison.
    """
    configured_secret = settings.INTERNAL_API_SECRET
    if not configured_secret or not configured_secret.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Internal service secret is not configured.",
        )

    candidate_token: str | None = None
    if authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate_token = parts[1]
        elif len(parts) == 1:
            candidate_token = parts[0]

    if not candidate_token and x_internal_secret:
        candidate_token = x_internal_secret.strip()

    if not candidate_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing internal service secret authorization header.",
        )

    if not secrets.compare_digest(candidate_token, configured_secret.strip()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal service secret.",
        )

    return candidate_token


def get_authenticated_user(
    x_user_identity_assertion: str | None = Header(None, alias="X-User-Identity-Assertion"),
    x_github_user_id: str | None = Header(None, alias="X-GitHub-User-Id"),
    db: Session = Depends(get_db),
    _internal_secret: str = Depends(verify_internal_service_secret),
) -> User:
    """
    Two-tier security Tier 2: Resolves user identity exclusively from a cryptographically
    verified server-side identity assertion. Client-provided identity headers cannot
    override or forge the session identity.
    """
    if not x_user_identity_assertion or not x_user_identity_assertion.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing verifiable user identity assertion.",
        )

    payload = verify_user_identity_assertion(x_user_identity_assertion)
    verified_user_id = str(payload["sub"]).strip()

    # Reject client spoofing: client-provided header must not contradict verified assertion
    if x_github_user_id and x_github_user_id.strip() != verified_user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Client-provided identity header does not match verified assertion.",
        )

    user = db.query(User).filter(User.github_user_id == verified_user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"User with GitHub ID {verified_user_id} not found.",
        )

    return user


def verify_connected_repository_access(
    repository_id: uuid.UUID | str,
    user: User,
    db: Session,
) -> ConnectedRepository:
    """
    Verifies that the requested repository exists and belongs to the authenticated user.
    Fails with 404 if not found, or 403 if owned by another user.
    """
    if isinstance(repository_id, str):
        try:
            repo_uuid = uuid.UUID(repository_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Invalid repository ID format: {repository_id}",
            )
    else:
        repo_uuid = repository_id

    repo = db.query(ConnectedRepository).filter(ConnectedRepository.id == repo_uuid).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Connected repository {repository_id} not found.",
        )

    if repo.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: user does not own this repository.",
        )

    return repo


def get_verified_repository(
    repository_id: str,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
) -> ConnectedRepository:
    """FastAPI dependency that resolves and verifies repository ownership."""
    return verify_connected_repository_access(repository_id, user, db)


def get_optional_authenticated_user(
    x_user_identity_assertion: str | None = Header(None, alias="X-User-Identity-Assertion"),
    x_github_user_id: str | None = Header(None, alias="X-GitHub-User-Id"),
    x_github_username: str | None = Header(None, alias="X-GitHub-Username"),
    x_github_email: str | None = Header(None, alias="X-GitHub-Email"),
    authorization: str | None = Header(None, alias="Authorization"),
    x_internal_secret: str | None = Header(None, alias="X-Internal-Secret"),
    db: Session = Depends(get_db),
) -> User | None:
    """
    Resolves the authenticated user if identity assertion or headers are provided.
    - If identity assertion is provided, verifies it strictly (fails with 401 if invalid/expired).
    - Identity assertions are always verified and paired with the internal service secret.
    - Unsigned identity fallback is available only when explicitly enabled outside production.
    - Production always fails closed when a verified assertion is missing.
    """
    if x_user_identity_assertion and x_user_identity_assertion.strip():
        verify_internal_service_secret(authorization, x_internal_secret)

        payload = verify_user_identity_assertion(x_user_identity_assertion)
        verified_user_id = str(payload["sub"]).strip()

        if x_github_user_id and x_github_user_id.strip() != verified_user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Client-provided identity header does not match verified assertion.",
            )

        user = db.query(User).filter(User.github_user_id == verified_user_id).first()
        if not user:
            from app.services.repository_service import get_or_create_user

            username = payload.get("username") or x_github_username or verified_user_id
            email = payload.get("email") or x_github_email
            user = get_or_create_user(
                db,
                github_user_id=verified_user_id,
                github_username=username,
                email=email,
            )
        return user

    if x_github_user_id and x_github_user_id.strip():
        if settings.ENVIRONMENT == "production" or not (
            settings.ENVIRONMENT in {"development", "testing"}
            and settings.ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Verified user identity assertion is required.",
            )
        from app.services.repository_service import get_or_create_user

        uname = (
            x_github_username.strip()
            if x_github_username
            else x_github_user_id.strip()
        )
        return get_or_create_user(
            db,
            github_user_id=x_github_user_id.strip(),
            github_username=uname,
            email=x_github_email.strip() if x_github_email else None,
        )

    if settings.ENVIRONMENT == "production":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    return None
