from __future__ import annotations

import ast
import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.services.architecture.api_extractor import (
    DiscoveredEndpoint,
    normalize_route_path,
)

logger = logging.getLogger(__name__)

# Authentication & authorization keywords
AUTH_KEYWORDS = {
    "auth",
    "authenticate",
    "authentication",
    "login",
    "logout",
    "signin",
    "signout",
    "signup",
    "jwt",
    "token",
    "protect",
    "protected",
    "permission",
    "permissions",
    "verify",
    "verified",
    "session",
    "security",
    "roles",
    "bearer",
    "oauth",
    "apikey",
    "api_key",
}

# Role names commonly used across frameworks
STANDARD_ROLES = {
    "admin",
    "administrator",
    "superuser",
    "root",
    "user",
    "member",
    "editor",
    "moderator",
    "viewer",
    "guest",
    "staff",
    "manager",
}

# Sensitive route patterns that ought to be protected
SENSITIVE_ROUTE_PATTERNS = [
    re.compile(r"/admin(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/users(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/settings(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/billing(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/account(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/manage(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/dashboard(?:/.*)?$", re.IGNORECASE),
    re.compile(r"/api/v\d+/(?:users|admin|settings|keys|secrets)", re.IGNORECASE),
]

# Patterns for hardcoded credentials / secret keys
SECRET_KEY_PATTERNS = [
    re.compile(
        r"(?i)\b(?P<var>SECRET_KEY|JWT_SECRET|AUTH_SECRET|API_KEY|PRIVATE_KEY|"
        r"TOKEN_SECRET|SESSION_SECRET|ENCRYPTION_KEY|SERVICE_SECRET)\s*=\s*"
        r"(?P<quote>['\"])(?P<val>[^'\"]{8,})(?P=quote)"
    ),
]


@dataclass(frozen=True)
class AuthProvider:
    """Represents an authentication provider, strategy, or manager detected in code."""

    provider_id: str
    name: str
    provider_type: str
    file_path: str
    line_number: int
    mechanisms: tuple[str, ...] = field(default_factory=tuple)
    auth_routes: tuple[str, ...] = field(default_factory=tuple)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthRequirement:
    """Represents a discrete authentication or authorization check attached to an endpoint."""

    requirement_id: str
    name: str
    requirement_type: str
    mechanism: str
    roles: tuple[str, ...] = field(default_factory=tuple)
    permissions: tuple[str, ...] = field(default_factory=tuple)
    is_authenticated: bool = True
    is_public: bool = False
    file_path: str = ""
    line_number: int = 1
    confidence: float = 1.0


@dataclass(frozen=True)
class ProtectedEndpoint:
    """Represents an API endpoint with evaluated authentication and authorization posture."""

    endpoint_id: str
    http_method: str
    route_path: str
    handler_name: str
    handler_declaration_id: str | None
    file_path: str
    start_line: int
    end_line: int
    framework: str
    protection_status: str  # "protected", "public", "unprotected", "ambiguous"
    requirements: tuple[AuthRequirement, ...] = field(default_factory=tuple)
    mechanisms: tuple[str, ...] = field(default_factory=tuple)
    roles_required: tuple[str, ...] = field(default_factory=tuple)
    permissions_required: tuple[str, ...] = field(default_factory=tuple)
    guard_chain: tuple[str, ...] = field(default_factory=tuple)
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class AuthFlowEdge:
    """
    Represents a connection between frontend auth calls, middleware, and backend endpoints.
    """

    flow_id: str
    source_node: str
    target_node: str
    flow_type: str
    mechanism: str
    file_path: str
    line_number: int
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class SecurityFinding:
    """Represents a static security diagnostic or warning regarding auth posture."""

    finding_id: str
    category: str
    severity: str  # "critical", "high", "medium", "low", "info"
    message: str
    file_path: str
    line_number: int
    evidence: str = ""  # Strictly sanitized, NEVER containing actual secret values


@dataclass(frozen=True)
class DiscoveredRolePermission:
    """
    Represents a discovered RBAC role, permission, or scope definition and its endpoint bindings.
    """

    name: str
    kind: str  # "role", "permission", "scope"
    framework: str
    file_path: str
    line_number: int
    associated_endpoints: tuple[str, ...] = field(default_factory=tuple)


def _generate_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _mask_js_comments_and_strings(code: str) -> str:
    """Masks comments and string literals in JS/TS source code to prevent regex false positives."""
    chars = list(code)
    i = 0
    n = len(chars)

    while i < n:
        if i + 1 < n and chars[i] == "/" and chars[i + 1] == "/":
            start = i
            while i < n and chars[i] not in ("\n", "\r"):
                i += 1
            for k in range(start, i):
                chars[k] = " "
        elif i + 1 < n and chars[i] == "/" and chars[i + 1] == "*":
            start = i
            i += 2
            while i + 1 < n and not (chars[i] == "*" and chars[i + 1] == "/"):
                if chars[i] not in ("\n", "\r"):
                    chars[i] = " "
                i += 1
            if i + 1 < n:
                chars[i] = " "
                chars[i + 1] = " "
                i += 2
        elif chars[i] in ('"', "'", "`"):
            quote = chars[i]
            start = i
            i += 1
            while i < n and chars[i] != quote:
                if chars[i] == "\\" and i + 1 < n:
                    if chars[i] not in ("\n", "\r"):
                        chars[i] = " "
                    i += 1
                if chars[i] not in ("\n", "\r"):
                    chars[i] = " "
                i += 1
            if i < n:
                chars[i] = " "
                i += 1
        else:
            i += 1

    return "".join(chars)


# ===========================================================================
# 1. FastAPI Security Extractor
# ===========================================================================


class FastApiAuthExtractor:
    """Extracts FastAPI authentication schemes, dependencies, and protected endpoints."""

    def extract(
        self,
        code: str,
        file_path: str,
        endpoints: list[DiscoveredEndpoint],
    ) -> tuple[
        list[AuthProvider], list[ProtectedEndpoint], list[AuthRequirement], list[SecurityFinding]
    ]:
        providers: list[AuthProvider] = []
        protected_endpoints: list[ProtectedEndpoint] = []
        all_reqs: list[AuthRequirement] = []
        findings: list[SecurityFinding] = []

        try:
            tree = ast.parse(code, filename=file_path)
        except SyntaxError:
            return providers, protected_endpoints, all_reqs, findings

        # 1. Detect FastAPI Security Providers
        # (OAuth2PasswordBearer, HTTPBearer, APIKeyHeader, etc.)
        schemes_detected: list[tuple[str, str, int]] = []  # (name, mechanism, line)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and isinstance(node.value, ast.Call):
                        func_name = ""
                        if isinstance(node.value.func, ast.Name):
                            func_name = node.value.func.id
                        elif isinstance(node.value.func, ast.Attribute):
                            func_name = node.value.func.attr

                        mech = "unknown"
                        if func_name in ("OAuth2PasswordBearer", "OAuth2AuthorizationCodeBearer"):
                            mech = "oauth2"
                        elif func_name in ("HTTPBearer", "HTTPDigest"):
                            mech = "bearer"
                        elif func_name in ("APIKeyHeader", "APIKeyQuery", "APIKeyCookie"):
                            mech = "api_key"
                        elif func_name in ("HTTPBasic",):
                            mech = "basic"

                        if mech != "unknown":
                            schemes_detected.append((target.id, mech, node.lineno))

        if schemes_detected:
            mechanisms = tuple(sorted({s[1] for s in schemes_detected}))
            providers.append(
                AuthProvider(
                    provider_id=_generate_id("prov", file_path, "fastapi_security"),
                    name="FastAPI Security",
                    provider_type="fastapi_security",
                    file_path=file_path,
                    line_number=schemes_detected[0][2],
                    mechanisms=mechanisms,
                    details={"schemes": [s[0] for s in schemes_detected]},
                )
            )

        # Map fast_api endpoints in this file
        file_endpoints = [
            e for e in endpoints if e.file_path == file_path and e.framework == "fastapi"
        ]
        for ep in file_endpoints:
            reqs: list[AuthRequirement] = []
            guard_chain: list[str] = []
            mechanisms: set[str] = set()
            roles_required: set[str] = set()
            permissions_required: set[str] = set()
            status = "unprotected"
            confidence = 1.0

            # Public paths check
            norm_path = normalize_route_path(ep.route_path).lower()
            if norm_path in ("/health", "/docs", "/redoc", "/openapi.json"):
                status = "public"

            # Check auth indicators in endpoint parameters & middlewares
            for ind in ep.auth_indicators + ep.middlewares:
                ind_lower = ind.lower()
                is_auth_dep = (
                    "depends(" in ind_lower
                    or "security(" in ind_lower
                    or any(k in ind_lower for k in AUTH_KEYWORDS)
                )

                if is_auth_dep:
                    mech = "bearer"
                    if "oauth2" in ind_lower:
                        mech = "oauth2"
                    elif "api_key" in ind_lower or "apikey" in ind_lower:
                        mech = "api_key"
                    elif "basic" in ind_lower:
                        mech = "basic"
                    elif "cookie" in ind_lower or "session" in ind_lower:
                        mech = "cookie"
                    elif "jwt" in ind_lower:
                        mech = "jwt"

                    # Check for scopes in Security(..., scopes=[...])
                    scopes: list[str] = []
                    scope_match = re.search(r"scopes\s*=\s*\[(.*?)\]", ind, re.IGNORECASE)
                    if scope_match:
                        for item in scope_match.group(1).split(","):
                            clean_item = item.strip().strip("'\"")
                            if clean_item:
                                scopes.append(clean_item)
                                if clean_item.lower() in STANDARD_ROLES:
                                    roles_required.add(clean_item.lower())
                                else:
                                    permissions_required.add(clean_item)

                    # Check for role in dependency name
                    for r in STANDARD_ROLES:
                        if r in ind_lower:
                            roles_required.add(r)

                    req = AuthRequirement(
                        requirement_id=_generate_id("req", file_path, ep.endpoint_id, ind[:30]),
                        name=ind.split("=")[-1].strip() if "=" in ind else ind,
                        requirement_type="dependency",
                        mechanism=mech,
                        roles=tuple(sorted(roles_required)),
                        permissions=tuple(sorted(permissions_required)),
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=0.95,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    guard_chain.append(f"FastAPI Dependency: {req.name}")
                    mechanisms.add(mech)
                    status = "protected"

            # Check if sensitive route is left unprotected
            if status == "unprotected":
                for pat in SENSITIVE_ROUTE_PATTERNS:
                    if pat.search(ep.route_path):
                        findings.append(
                            SecurityFinding(
                                finding_id=_generate_id(
                                    "sec", file_path, ep.endpoint_id, "unprotected"
                                ),
                                category="unprotected_route",
                                severity="high"
                                if ep.http_method in ("POST", "PUT", "DELETE", "PATCH")
                                else "medium",
                                message=(
                                    f"Sensitive endpoint '{ep.http_method} {ep.route_path}' "
                                    "has no authentication dependency."
                                ),
                                file_path=file_path,
                                line_number=ep.start_line,
                                evidence=f"@app.{ep.http_method.lower()}('{ep.route_path}')",
                            )
                        )
                        break

            protected_endpoints.append(
                ProtectedEndpoint(
                    endpoint_id=ep.endpoint_id,
                    http_method=ep.http_method,
                    route_path=ep.route_path,
                    handler_name=ep.handler_name,
                    handler_declaration_id=ep.handler_declaration_id,
                    file_path=ep.file_path,
                    start_line=ep.start_line,
                    end_line=ep.end_line,
                    framework=ep.framework,
                    protection_status=status,
                    requirements=tuple(reqs),
                    mechanisms=tuple(sorted(mechanisms)),
                    roles_required=tuple(sorted(roles_required)),
                    permissions_required=tuple(sorted(permissions_required)),
                    guard_chain=tuple(guard_chain),
                    confidence=confidence,
                    evidence=f"FastAPI handler {ep.handler_name} with {len(reqs)} guards",
                )
            )

        return providers, protected_endpoints, all_reqs, findings


# ===========================================================================
# 2. Flask & Django / DRF Auth Extractor
# ===========================================================================


class FlaskAndDjangoAuthExtractor:
    """
    Extracts Flask and Django / DRF authentication schemes, decorators, and permission classes.
    """

    def extract(
        self,
        code: str,
        file_path: str,
        endpoints: list[DiscoveredEndpoint],
    ) -> tuple[
        list[AuthProvider], list[ProtectedEndpoint], list[AuthRequirement], list[SecurityFinding]
    ]:
        providers: list[AuthProvider] = []
        protected_endpoints: list[ProtectedEndpoint] = []
        all_reqs: list[AuthRequirement] = []
        findings: list[SecurityFinding] = []

        try:
            tree = ast.parse(code, filename=file_path)
        except SyntaxError:
            return providers, protected_endpoints, all_reqs, findings

        # Check for Flask-Login, Flask-JWT-Extended, and DRF Auth configurations
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and isinstance(node.value, ast.Call):
                        fn_name = ""
                        if isinstance(node.value.func, ast.Name):
                            fn_name = node.value.func.id
                        elif isinstance(node.value.func, ast.Attribute):
                            fn_name = node.value.func.attr

                        if fn_name == "LoginManager":
                            providers.append(
                                AuthProvider(
                                    provider_id=_generate_id("prov", file_path, "flask_login"),
                                    name="Flask-Login",
                                    provider_type="flask_login",
                                    file_path=file_path,
                                    line_number=node.lineno,
                                    mechanisms=("session",),
                                    details={"session_protection": "basic"},
                                )
                            )
                        elif fn_name == "JWTManager":
                            providers.append(
                                AuthProvider(
                                    provider_id=_generate_id("prov", file_path, "flask_jwt"),
                                    name="Flask-JWT-Extended",
                                    provider_type="flask_jwt",
                                    file_path=file_path,
                                    line_number=node.lineno,
                                    mechanisms=("jwt", "bearer"),
                                    details={"jwt_type": "access_token"},
                                )
                            )

            elif isinstance(node, ast.ClassDef):
                # Inspect DRF ViewSets / APIViews
                drf_perms: list[str] = []
                drf_auths: list[str] = []
                for item in node.body:
                    if isinstance(item, ast.Assign):
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name):
                                if tgt.id == "permission_classes" and isinstance(
                                    item.value, (ast.List, ast.Tuple)
                                ):
                                    for elt in item.value.elts:
                                        if isinstance(elt, ast.Name):
                                            drf_perms.append(elt.id)
                                elif tgt.id == "authentication_classes" and isinstance(
                                    item.value, (ast.List, ast.Tuple)
                                ):
                                    for elt in item.value.elts:
                                        if isinstance(elt, ast.Name):
                                            drf_auths.append(elt.id)

                if drf_perms or drf_auths:
                    providers.append(
                        AuthProvider(
                            provider_id=_generate_id("prov", file_path, node.name, "drf"),
                            name="Django REST Framework Auth",
                            provider_type="drf",
                            file_path=file_path,
                            line_number=node.lineno,
                            mechanisms=tuple(
                                sorted(
                                    {
                                        "jwt"
                                        if "jwt" in a.lower()
                                        else "bearer"
                                        if "token" in a.lower()
                                        else "session"
                                        for a in drf_auths
                                    }
                                    or ["session"]
                                )
                            ),
                            details={
                                "view_class": node.name,
                                "permission_classes": drf_perms,
                                "authentication_classes": drf_auths,
                            },
                        )
                    )

        # Process Flask & Django/DRF endpoints in this file
        file_endpoints = [
            e
            for e in endpoints
            if e.file_path == file_path and e.framework in ("flask", "django_rest")
        ]
        for ep in file_endpoints:
            reqs: list[AuthRequirement] = []
            guard_chain: list[str] = []
            mechanisms: set[str] = set()
            roles_required: set[str] = set()
            permissions_required: set[str] = set()
            status = "unprotected"

            # Check indicators
            for ind in ep.auth_indicators + ep.middlewares:
                ind_clean = ind.strip()
                ind_lower = ind_clean.lower()

                if "allowany" in ind_lower:
                    req = AuthRequirement(
                        requirement_id=_generate_id("req", file_path, ep.endpoint_id, "AllowAny"),
                        name="AllowAny",
                        requirement_type="permission_class",
                        mechanism="none",
                        is_authenticated=False,
                        is_public=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=1.0,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    status = "public"
                    guard_chain.append("DRF Permission: AllowAny")
                    continue

                if (
                    "isauthenticated" in ind_lower
                    or "login_required" in ind_lower
                    or "jwt_required" in ind_lower
                    or "jwt" in ind_lower
                ):
                    mech = (
                        "jwt"
                        if "jwt" in ind_lower
                        else "session"
                        if "login" in ind_lower
                        else "bearer"
                    )
                    req = AuthRequirement(
                        requirement_id=_generate_id("req", file_path, ep.endpoint_id, ind_clean),
                        name=ind_clean,
                        requirement_type="decorator"
                        if ind_clean.startswith("@")
                        else "permission_class",
                        mechanism=mech,
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=1.0,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    mechanisms.add(mech)
                    status = "protected"
                    guard_chain.append(f"Auth Guard: {ind_clean}")

                if "isadminuser" in ind_lower or "admin" in ind_lower:
                    roles_required.add("admin")
                    req = AuthRequirement(
                        requirement_id=_generate_id(
                            "req", file_path, ep.endpoint_id, "IsAdminUser"
                        ),
                        name="IsAdminUser",
                        requirement_type="permission_class",
                        mechanism="session",
                        roles=("admin",),
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=1.0,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    status = "protected"
                    guard_chain.append("Role Requirement: admin")

                # Roles check in Flask @roles_accepted('admin', 'editor')
                roles_match = re.search(r"roles_(?:accepted|required)\s*\((.*?)\)", ind_clean)
                if roles_match:
                    found_roles = [
                        r.strip().strip("'\"") for r in roles_match.group(1).split(",") if r.strip()
                    ]
                    for r in found_roles:
                        roles_required.add(r)
                    req = AuthRequirement(
                        requirement_id=_generate_id(
                            "req", file_path, ep.endpoint_id, "roles_accepted"
                        ),
                        name=f"roles_accepted({','.join(found_roles)})",
                        requirement_type="decorator",
                        mechanism="session",
                        roles=tuple(sorted(found_roles)),
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=1.0,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    status = "protected"
                    guard_chain.append(f"Flask Roles: {','.join(found_roles)}")

            # Check for permissive AllowAny on sensitive routes
            if status == "public":
                for pat in SENSITIVE_ROUTE_PATTERNS:
                    if pat.search(ep.route_path):
                        findings.append(
                            SecurityFinding(
                                finding_id=_generate_id(
                                    "sec", file_path, ep.endpoint_id, "permissive"
                                ),
                                category="permissive_permission",
                                severity="high",
                                message=(
                                    f"Sensitive endpoint '{ep.http_method} {ep.route_path}' "
                                    "explicitly permits unauthenticated access (AllowAny / Public)."
                                ),
                                file_path=file_path,
                                line_number=ep.start_line,
                                evidence="permission_classes = [AllowAny]",
                            )
                        )
                        break
            elif status == "unprotected":
                for pat in SENSITIVE_ROUTE_PATTERNS:
                    if pat.search(ep.route_path):
                        findings.append(
                            SecurityFinding(
                                finding_id=_generate_id(
                                    "sec", file_path, ep.endpoint_id, "unprotected"
                                ),
                                category="unprotected_route",
                                severity="high"
                                if ep.http_method in ("POST", "PUT", "DELETE", "PATCH")
                                else "medium",
                                message=(
                                    f"Sensitive endpoint '{ep.http_method} {ep.route_path}' "
                                    "lacks authentication decorators or permission classes."
                                ),
                                file_path=file_path,
                                line_number=ep.start_line,
                                evidence=f"{ep.framework} handler {ep.handler_name}",
                            )
                        )
                        break

            protected_endpoints.append(
                ProtectedEndpoint(
                    endpoint_id=ep.endpoint_id,
                    http_method=ep.http_method,
                    route_path=ep.route_path,
                    handler_name=ep.handler_name,
                    handler_declaration_id=ep.handler_declaration_id,
                    file_path=ep.file_path,
                    start_line=ep.start_line,
                    end_line=ep.end_line,
                    framework=ep.framework,
                    protection_status=status,
                    requirements=tuple(reqs),
                    mechanisms=tuple(sorted(mechanisms)),
                    roles_required=tuple(sorted(roles_required)),
                    permissions_required=tuple(sorted(permissions_required)),
                    guard_chain=tuple(guard_chain),
                    confidence=1.0,
                    evidence=f"{ep.framework} endpoint with {len(reqs)} requirements",
                )
            )

        return providers, protected_endpoints, all_reqs, findings


# ===========================================================================
# 3. Express & Next.js Auth Extractor
# ===========================================================================


class JsTsAuthExtractor:
    """Extracts Passport.js, NextAuth, and custom Express/Next.js middleware auth postures."""

    def extract(
        self,
        code: str,
        file_path: str,
        endpoints: list[DiscoveredEndpoint],
        middleware_matchers: list[str] | None = None,
    ) -> tuple[
        list[AuthProvider],
        list[ProtectedEndpoint],
        list[AuthRequirement],
        list[SecurityFinding],
        list[AuthFlowEdge],
    ]:
        providers: list[AuthProvider] = []
        protected_endpoints: list[ProtectedEndpoint] = []
        all_reqs: list[AuthRequirement] = []
        findings: list[SecurityFinding] = []
        flows: list[AuthFlowEdge] = []

        masked = _mask_js_comments_and_strings(code)

        # 1. Detect NextAuth configuration (in [...nextauth]/route.ts, auth.ts, etc.)
        is_nextauth = (
            "next-auth" in code
            or "NextAuth(" in masked
            or "nextauth" in file_path.lower()
            or (
                "providers:" in masked
                and (
                    "next-auth" in code
                    or "NextAuth" in code
                    or ("session" in code.lower() and "callbacks" in code.lower())
                )
            )
        )
        if is_nextauth:
            oauth_providers: list[str] = []
            for p in (
                "github",
                "google",
                "discord",
                "facebook",
                "auth0",
                "azure-ad",
                "credentials",
            ):
                if re.search(rf"\b{p}\b", code, re.IGNORECASE):
                    oauth_providers.append(p)

            providers.append(
                AuthProvider(
                    provider_id=_generate_id("prov", file_path, "nextauth"),
                    name="NextAuth.js",
                    provider_type="nextauth",
                    file_path=file_path,
                    line_number=1,
                    mechanisms=("oauth2", "jwt", "session"),
                    auth_routes=("/api/auth/[...nextauth]",),
                    details={
                        "providers": oauth_providers,
                        "session_strategy": "jwt" if "jwt" in code.lower() else "database",
                    },
                )
            )

        # 2. Detect Passport.js
        if "passport.use" in masked or "passport.authenticate" in masked:
            strategies: list[str] = []
            strat_matches = re.findall(
                r"passport\.use\s*\(\s*(?:new\s+)?([A-Za-z0-9_]+)Strategy", code
            )
            for sm in strat_matches:
                strategies.append(sm.lower())

            providers.append(
                AuthProvider(
                    provider_id=_generate_id("prov", file_path, "passport"),
                    name="Passport.js",
                    provider_type="passport",
                    file_path=file_path,
                    line_number=1,
                    mechanisms=tuple(
                        sorted(
                            {
                                "jwt" if "jwt" in s else "session" if "local" in s else "bearer"
                                for s in strategies
                            }
                            or ["session"]
                        )
                    ),
                    details={"strategies": strategies},
                )
            )

        # 3. Detect Next.js Middleware matcher and guards (middleware.ts)
        active_matchers = list(middleware_matchers or [])
        if "middleware" in file_path.lower():
            matcher_match = re.search(
                r"matcher\s*:\s*(?:\[(.*?)\]|['\"]([^'\"]+)['\"])", code, re.DOTALL
            )
            if matcher_match:
                if matcher_match.group(1):
                    for m in matcher_match.group(1).split(","):
                        clean_m = m.strip().strip("'\"")
                        if clean_m and clean_m not in active_matchers:
                            active_matchers.append(clean_m)
                elif matcher_match.group(2):
                    clean_m = matcher_match.group(2).strip()
                    if clean_m not in active_matchers:
                        active_matchers.append(clean_m)

            has_auth_guard = (
                "withauth" in masked.lower()
                or "auth as middleware" in masked.lower()
                or "gettoken" in masked.lower()
                or "auth()" in masked
            )
            if has_auth_guard:
                providers.append(
                    AuthProvider(
                        provider_id=_generate_id("prov", file_path, "nextjs_middleware"),
                        name="Next.js Auth Middleware",
                        provider_type="nextjs_middleware",
                        file_path=file_path,
                        line_number=1,
                        mechanisms=("cookie", "jwt", "session"),
                        details={"matchers": active_matchers},
                    )
                )

        # 4. Process Express / Next.js endpoints
        file_endpoints = [
            e
            for e in endpoints
            if e.file_path == file_path and e.framework in ("express", "nextjs")
        ]
        for ep in file_endpoints:
            reqs: list[AuthRequirement] = []
            guard_chain: list[str] = []
            mechanisms: set[str] = set()
            roles_required: set[str] = set()
            permissions_required: set[str] = set()
            status = "unprotected"

            # Check if covered by Next.js middleware matchers
            for matcher in active_matchers:
                prefix = matcher.replace(":path*", "").rstrip("/")
                if ep.route_path.startswith(prefix) or matcher == "/:path*":
                    req = AuthRequirement(
                        requirement_id=_generate_id("req", file_path, ep.endpoint_id, matcher),
                        name=f"Next.js Middleware ({matcher})",
                        requirement_type="middleware",
                        mechanism="cookie",
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=1,
                        confidence=0.9,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    guard_chain.append(f"Middleware Matcher: {matcher}")
                    mechanisms.add("cookie")
                    status = "protected"
                    flows.append(
                        AuthFlowEdge(
                            flow_id=_generate_id("flow", file_path, ep.endpoint_id, "middleware"),
                            source_node=f"{file_path}:middleware",
                            target_node=f"{ep.http_method} {ep.route_path}",
                            flow_type="middleware_guard",
                            mechanism="cookie",
                            file_path=file_path,
                            line_number=1,
                            confidence=0.9,
                            evidence=f"Route matches middleware matcher '{matcher}'",
                        )
                    )

            # Check Next.js session check in handler body
            if ep.framework == "nextjs":
                if ep.route_path.startswith("/api/auth/"):
                    status = "public"
                else:
                    # Look inside handler body for auth() / getServerSession
                    max_end = max(ep.end_line, ep.start_line + 50)
                    all_lines = code.splitlines()
                    start_slice = max(0, ep.start_line - 1)
                    end_slice = min(len(all_lines), max_end)
                    handler_lines = all_lines[start_slice:end_slice]
                    handler_text = "\n".join(handler_lines)
                    if "auth()" in handler_text or "getServerSession" in handler_text:
                        req = AuthRequirement(
                            requirement_id=_generate_id(
                                "req", file_path, ep.endpoint_id, "session_check"
                            ),
                            name="auth() session check",
                            requirement_type="session_check",
                            mechanism="session",
                            is_authenticated=True,
                            file_path=file_path,
                            line_number=ep.start_line,
                            confidence=1.0,
                        )
                        reqs.append(req)
                        all_reqs.append(req)
                        guard_chain.append("NextAuth session check (await auth())")
                        mechanisms.add("session")
                        status = "protected"

            # Check Express middlewares
            line_idx = ep.start_line - 1
            all_lines = code.splitlines()
            line_content = all_lines[line_idx] if 0 <= line_idx < len(all_lines) else ""
            mw_candidates = list(ep.middlewares) + list(ep.auth_indicators)
            known_mws = (
                "verifyToken",
                "requireAuth",
                "authenticateToken",
                "passport.authenticate",
                "checkRole",
                "requireRole",
            )
            for common_mw in known_mws:
                if common_mw in line_content:
                    mw_candidates.append(common_mw)

            for mw in mw_candidates:
                mw_lower = mw.lower()
                is_auth_mw = (
                    "passport.authenticate" in mw_lower
                    or "verifytoken" in mw_lower
                    or "requireauth" in mw_lower
                    or "authenticatetoken" in mw_lower
                    or "authmiddleware" in mw_lower
                    or "checkauth" in mw_lower
                    or any(
                        k in mw_lower
                        for k in (
                            "verify",
                            "token",
                            "auth",
                            "passport",
                            "login",
                            "jwt",
                            "session",
                        )
                    )
                )
                if is_auth_mw:
                    mech = "jwt" if "jwt" in mw_lower or "token" in mw_lower else "session"
                    req = AuthRequirement(
                        requirement_id=_generate_id("req", file_path, ep.endpoint_id, mw),
                        name=mw,
                        requirement_type="middleware",
                        mechanism=mech,
                        is_authenticated=True,
                        file_path=file_path,
                        line_number=ep.start_line,
                        confidence=1.0,
                    )
                    reqs.append(req)
                    all_reqs.append(req)
                    guard_chain.append(f"Express Middleware: {mw}")
                    mechanisms.add(mech)
                    status = "protected"

                # Check role middleware e.g. checkRole(['admin'])
                role_match = re.search(
                    r"(?:checkRole|requireRole|hasRole)\s*\(\s*\[?(.*?)\]?\s*\)",
                    line_content or mw,
                    re.IGNORECASE,
                )
                if role_match:
                    for r in role_match.group(1).split(","):
                        clean_r = r.strip().strip("'\"")
                        if clean_r:
                            roles_required.add(clean_r)
                            guard_chain.append(f"Required Role: {clean_r}")

            # Check for unprotected sensitive route
            if status == "unprotected":
                for pat in SENSITIVE_ROUTE_PATTERNS:
                    if pat.search(ep.route_path):
                        findings.append(
                            SecurityFinding(
                                finding_id=_generate_id(
                                    "sec", file_path, ep.endpoint_id, "unprotected"
                                ),
                                category="unprotected_route",
                                severity="high"
                                if ep.http_method in ("POST", "PUT", "DELETE", "PATCH")
                                else "medium",
                                message=(
                                    f"Sensitive endpoint '{ep.http_method} {ep.route_path}' "
                                    "lacks authentication middleware or session check."
                                ),
                                file_path=file_path,
                                line_number=ep.start_line,
                                evidence=f"{ep.framework} handler {ep.handler_name}",
                            )
                        )
                        break

            protected_endpoints.append(
                ProtectedEndpoint(
                    endpoint_id=ep.endpoint_id,
                    http_method=ep.http_method,
                    route_path=ep.route_path,
                    handler_name=ep.handler_name,
                    handler_declaration_id=ep.handler_declaration_id,
                    file_path=ep.file_path,
                    start_line=ep.start_line,
                    end_line=ep.end_line,
                    framework=ep.framework,
                    protection_status=status,
                    requirements=tuple(reqs),
                    mechanisms=tuple(sorted(mechanisms)),
                    roles_required=tuple(sorted(roles_required)),
                    permissions_required=tuple(sorted(permissions_required)),
                    guard_chain=tuple(guard_chain),
                    confidence=1.0,
                    evidence=f"{ep.framework} route with {len(reqs)} guards",
                )
            )

        # 5. Extract Frontend Auth Calls & Flows
        lines = code.splitlines()
        for idx, line in enumerate(lines, start=1):
            # NextAuth signIn
            if "signIn(" in line:
                m = re.search(r"signIn\s*\(\s*['\"]([^'\"]+)['\"]", line)
                provider_hint = m.group(1) if m else "default"
                flows.append(
                    AuthFlowEdge(
                        flow_id=_generate_id("flow", file_path, str(idx), "signIn"),
                        source_node=f"{file_path}:{idx}:signIn",
                        target_node=f"/api/auth/signin/{provider_hint}",
                        flow_type="login_flow",
                        mechanism="oauth2" if provider_hint != "credentials" else "jwt",
                        file_path=file_path,
                        line_number=idx,
                        confidence=0.95,
                        evidence=line.strip()[:100],
                    )
                )

            # NextAuth signOut
            if "signOut(" in line:
                flows.append(
                    AuthFlowEdge(
                        flow_id=_generate_id("flow", file_path, str(idx), "signOut"),
                        source_node=f"{file_path}:{idx}:signOut",
                        target_node="/api/auth/signout",
                        flow_type="logout_flow",
                        mechanism="session",
                        file_path=file_path,
                        line_number=idx,
                        confidence=0.95,
                        evidence=line.strip()[:100],
                    )
                )

            # Bearer token header in API client
            if "Authorization" in line and ("Bearer" in line or "bearer" in line):
                flows.append(
                    AuthFlowEdge(
                        flow_id=_generate_id("flow", file_path, str(idx), "bearer_header"),
                        source_node=f"{file_path}:{idx}:auth_header",
                        target_node="Backend API Endpoints",
                        flow_type="protected_call",
                        mechanism="bearer",
                        file_path=file_path,
                        line_number=idx,
                        confidence=0.9,
                        evidence="Authorization: Bearer <token>",
                    )
                )

        return providers, protected_endpoints, all_reqs, findings, flows


# ===========================================================================
# 4. Secret Safeguard Scanner
# ===========================================================================


class SecretSafeguardScanner:
    """
    Statically detects potential hardcoded secret keys or tokens in code.
    CRITICAL: Never exposes or returns the actual secret value!
    """

    def scan(self, code: str, file_path: str) -> list[SecurityFinding]:
        findings: list[SecurityFinding] = []

        # Ignore test files, fixture files, and example templates from hardcoded alerts
        norm_path = file_path.lower()
        if any(ign in norm_path for ign in ("test", "fixture", "mock", ".example", "conftest")):
            return findings

        for pat in SECRET_KEY_PATTERNS:
            for match in pat.finditer(code):
                var_name = match.group("var")
                val = match.group("val").strip()

                # Filter obvious placeholders or dummy values
                if val.lower() in (
                    "your_secret_key_here",
                    "changeme",
                    "placeholder",
                    "secret",
                    "xxx",
                    "12345678",
                ):
                    continue

                line_num = code[: match.start()].count("\n") + 1
                sanitized_evidence = f"{var_name} = '***REDACTED***'"

                findings.append(
                    SecurityFinding(
                        finding_id=_generate_id("sec_secret", file_path, str(line_num), var_name),
                        category="hardcoded_secret_indicator",
                        severity="high",
                        message=(
                            f"Potential hardcoded secret or token detected in '{var_name}'. "
                            "Move credentials to environment variables."
                        ),
                        file_path=file_path,
                        line_number=line_num,
                        evidence=sanitized_evidence,
                    )
                )

        return findings


# ===========================================================================
# 5. Unified Auth Flow Extractor
# ===========================================================================


class AuthFlowExtractor:
    """
    Unified static analyzer for authentication mechanisms,
    protected endpoints, and authorization flows.
    """

    def __init__(self) -> None:
        self.fastapi_extractor = FastApiAuthExtractor()
        self.flask_django_extractor = FlaskAndDjangoAuthExtractor()
        self.jsts_extractor = JsTsAuthExtractor()
        self.secret_scanner = SecretSafeguardScanner()

    def extract(
        self,
        files: dict[str, str],
        endpoints: list[DiscoveredEndpoint],
    ) -> tuple[
        list[AuthProvider],
        list[ProtectedEndpoint],
        list[AuthRequirement],
        list[DiscoveredRolePermission],
        list[AuthFlowEdge],
        list[SecurityFinding],
    ]:
        providers: list[AuthProvider] = []
        protected_endpoints: list[ProtectedEndpoint] = []
        all_reqs: list[AuthRequirement] = []
        all_flows: list[AuthFlowEdge] = []
        all_findings: list[SecurityFinding] = []
        roles_permissions: dict[tuple[str, str], DiscoveredRolePermission] = {}

        # 1. Pre-scan for Next.js middleware matchers across all files
        global_matchers: list[str] = []
        for file_path, code in files.items():
            if "middleware" in file_path.lower():
                m_match = re.search(
                    r"matcher\s*:\s*(?:\[(.*?)\]|['\"]([^'\"]+)['\"])", code, re.DOTALL
                )
                if m_match:
                    if m_match.group(1):
                        for m in m_match.group(1).split(","):
                            clean_m = m.strip().strip("'\"")
                            if clean_m and clean_m not in global_matchers:
                                global_matchers.append(clean_m)
                    elif m_match.group(2):
                        clean_m = m_match.group(2).strip()
                        if clean_m and clean_m not in global_matchers:
                            global_matchers.append(clean_m)

        # 2. Process files by language/framework
        for file_path, code in files.items():
            norm_path = file_path.replace("\\", "/").lstrip("/")

            # Check secrets (safeguard)
            sec_findings = self.secret_scanner.scan(code, norm_path)
            all_findings.extend(sec_findings)

            if norm_path.endswith(".py"):
                # FastAPI
                p_fa, ep_fa, req_fa, f_fa = self.fastapi_extractor.extract(
                    code, norm_path, endpoints
                )
                providers.extend(p_fa)
                protected_endpoints.extend(ep_fa)
                all_reqs.extend(req_fa)
                all_findings.extend(f_fa)

                # Flask & Django/DRF
                p_fd, ep_fd, req_fd, f_fd = self.flask_django_extractor.extract(
                    code, norm_path, endpoints
                )
                providers.extend(p_fd)
                protected_endpoints.extend(ep_fd)
                all_reqs.extend(req_fd)
                all_findings.extend(f_fd)

            elif norm_path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
                # Express & Next.js
                p_js, ep_js, req_js, f_js, fl_js = self.jsts_extractor.extract(
                    code, norm_path, endpoints, middleware_matchers=global_matchers
                )
                providers.extend(p_js)
                protected_endpoints.extend(ep_js)
                all_reqs.extend(req_js)
                all_findings.extend(f_js)
                all_flows.extend(fl_js)

        # 2. Extract roles and permissions from requirements and protected endpoints
        for ep in protected_endpoints:
            for r in ep.roles_required:
                key = (r, "role")
                if key not in roles_permissions:
                    roles_permissions[key] = DiscoveredRolePermission(
                        name=r,
                        kind="role",
                        framework=ep.framework,
                        file_path=ep.file_path,
                        line_number=ep.start_line,
                        associated_endpoints=(ep.route_path,),
                    )
                else:
                    existing = roles_permissions[key]
                    if ep.route_path not in existing.associated_endpoints:
                        roles_permissions[key] = DiscoveredRolePermission(
                            name=existing.name,
                            kind=existing.kind,
                            framework=existing.framework,
                            file_path=existing.file_path,
                            line_number=existing.line_number,
                            associated_endpoints=existing.associated_endpoints + (ep.route_path,),
                        )

            for p in ep.permissions_required:
                key = (p, "permission")
                if key not in roles_permissions:
                    roles_permissions[key] = DiscoveredRolePermission(
                        name=p,
                        kind="permission",
                        framework=ep.framework,
                        file_path=ep.file_path,
                        line_number=ep.start_line,
                        associated_endpoints=(ep.route_path,),
                    )
                else:
                    existing = roles_permissions[key]
                    if ep.route_path not in existing.associated_endpoints:
                        roles_permissions[key] = DiscoveredRolePermission(
                            name=existing.name,
                            kind=existing.kind,
                            framework=existing.framework,
                            file_path=existing.file_path,
                            line_number=existing.line_number,
                            associated_endpoints=existing.associated_endpoints + (ep.route_path,),
                        )

        # Ensure any endpoints not processed above (e.g. from unsupported frameworks) are marked
        processed_ids = {pe.endpoint_id for pe in protected_endpoints}
        for ep in endpoints:
            if ep.endpoint_id not in processed_ids:
                protected_endpoints.append(
                    ProtectedEndpoint(
                        endpoint_id=ep.endpoint_id,
                        http_method=ep.http_method,
                        route_path=ep.route_path,
                        handler_name=ep.handler_name,
                        handler_declaration_id=ep.handler_declaration_id,
                        file_path=ep.file_path,
                        start_line=ep.start_line,
                        end_line=ep.end_line,
                        framework=ep.framework,
                        protection_status="ambiguous" if ep.auth_indicators else "unprotected",
                        requirements=(),
                        mechanisms=(),
                        roles_required=(),
                        permissions_required=(),
                        guard_chain=(),
                        confidence=0.5,
                        evidence="Generic or unsupported framework route",
                    )
                )

        return (
            providers,
            protected_endpoints,
            all_reqs,
            sorted(roles_permissions.values(), key=lambda rp: (rp.kind, rp.name)),
            all_flows,
            all_findings,
        )
