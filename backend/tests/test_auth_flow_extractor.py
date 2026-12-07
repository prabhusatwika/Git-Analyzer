from __future__ import annotations

from app.services.architecture.api_extractor import ApiExtractor
from app.services.architecture.auth_flow_extractor import (
    AuthFlowExtractor,
    FastApiAuthExtractor,
    FlaskAndDjangoAuthExtractor,
    JsTsAuthExtractor,
    SecretSafeguardScanner,
)


def test_fastapi_security_extraction() -> None:
    code = """
from fastapi import FastAPI, Depends, Security
from fastapi.security import OAuth2PasswordBearer, HTTPBearer, APIKeyHeader

app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
api_key_header = APIKeyHeader(name="X-API-Key")

async def get_current_user(token: str = Depends(oauth2_scheme)):
    return {"username": "alice", "roles": ["admin"]}

@app.get("/api/users/me")
async def read_users_me(current_user: dict = Depends(get_current_user)):
    return current_user

@app.delete("/api/admin/users/{user_id}")
async def delete_user(
    user_id: int,
    user: dict = Security(get_current_user, scopes=["admin", "users:delete"]),
):
    return {"deleted": user_id}

@app.get("/health")
async def health():
    return {"status": "ok"}
"""
    api_extractor = ApiExtractor()
    endpoints = api_extractor.extract(code, "app/api.py")
    assert len(endpoints) == 3

    fastapi_auth = FastApiAuthExtractor()
    providers, protected_eps, reqs, findings = fastapi_auth.extract(code, "app/api.py", endpoints)

    assert len(providers) >= 1
    assert providers[0].name == "FastAPI Security"
    assert "oauth2" in providers[0].mechanisms
    assert "api_key" in providers[0].mechanisms

    eps_by_path = {e.route_path: e for e in protected_eps}
    assert "/api/users/me" in eps_by_path
    assert eps_by_path["/api/users/me"].protection_status == "protected"
    assert eps_by_path["/api/users/me"].confidence == 1.0

    assert "/api/admin/users/{user_id}" in eps_by_path
    admin_ep = eps_by_path["/api/admin/users/{user_id}"]
    assert admin_ep.protection_status == "protected"
    assert "admin" in admin_ep.roles_required
    assert "users:delete" in admin_ep.permissions_required

    assert "/health" in eps_by_path
    assert eps_by_path["/health"].protection_status == "public"


def test_flask_auth_extraction() -> None:
    code = """
from flask import Flask
from flask_login import LoginManager, login_required
from flask_jwt_extended import JWTManager, jwt_required

app = Flask(__name__)
login_manager = LoginManager(app)
jwt = JWTManager(app)

@app.route("/api/dashboard", methods=["GET"])
@login_required
def dashboard():
    return "dashboard"

@app.route("/api/protected-jwt", methods=["POST"])
@jwt_required()
def protected_jwt():
    return "jwt"

@app.route("/api/public-info", methods=["GET"])
def public_info():
    return "public"
"""
    api_extractor = ApiExtractor()
    endpoints = api_extractor.extract(code, "app/routes.py")

    flask_auth = FlaskAndDjangoAuthExtractor()
    providers, protected_eps, reqs, findings = flask_auth.extract(code, "app/routes.py", endpoints)

    provider_names = {p.name for p in providers}
    assert "Flask-Login" in provider_names
    assert "Flask-JWT-Extended" in provider_names

    eps_by_path = {e.route_path: e for e in protected_eps}
    assert eps_by_path["/api/dashboard"].protection_status == "protected"
    assert "session" in eps_by_path["/api/dashboard"].mechanisms

    assert eps_by_path["/api/protected-jwt"].protection_status == "protected"
    assert "jwt" in eps_by_path["/api/protected-jwt"].mechanisms

    assert eps_by_path["/api/public-info"].protection_status == "unprotected"


def test_drf_permissions_extraction() -> None:
    code = """
from rest_framework.views import APIView
from rest_framework.permissions import IsAuthenticated, IsAdminUser, AllowAny
from rest_framework_simplejwt.authentication import JWTAuthentication

class UserProfileView(APIView):
    permission_classes = [IsAuthenticated]
    authentication_classes = [JWTAuthentication]

    def get(self, request):
        return Response({})

class AdminSettingsView(APIView):
    permission_classes = [IsAdminUser]

    def post(self, request):
        return Response({})

class PublicCatalogView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        return Response({})
"""
    api_extractor = ApiExtractor()
    endpoints = api_extractor.extract(code, "app/drf_views.py")

    drf_auth = FlaskAndDjangoAuthExtractor()
    providers, protected_eps, reqs, findings = drf_auth.extract(code, "app/drf_views.py", endpoints)

    assert any(p.name == "Django REST Framework Auth" for p in providers)

    eps_by_name = {e.handler_name: e for e in protected_eps}
    assert eps_by_name["UserProfileView.get"].protection_status == "protected"
    assert eps_by_name["AdminSettingsView.post"].protection_status == "protected"
    assert "admin" in eps_by_name["AdminSettingsView.post"].roles_required
    assert eps_by_name["PublicCatalogView.get"].protection_status == "public"


def test_nextjs_middleware_and_nextauth_extraction() -> None:
    middleware_code = """
import { withAuth } from "next-auth/middleware";

export default withAuth({
  callbacks: {
    authorized: ({ token }) => !!token,
  },
});

export const config = {
  matcher: ["/dashboard/:path*", "/api/:path*"],
};
"""
    route_code = """
import { NextResponse } from 'next/server';
import { auth } from '@/auth';

export async function GET(request: Request) {
    const session = await auth();
    if (!session) {
        return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }
    return NextResponse.json({ user: session.user });
}
"""
    nextauth_config_code = """
import NextAuth from "next-auth";
import GithubProvider from "next-auth/providers/github";
import GoogleProvider from "next-auth/providers/google";

export const { handlers, auth, signIn, signOut } = NextAuth({
    providers: [
        GithubProvider({ clientId: "id", clientSecret: "secret" }),
        GoogleProvider({ clientId: "id", clientSecret: "secret" }),
    ],
    session: { strategy: "jwt" },
});
"""
    api_extractor = ApiExtractor()
    endpoints = api_extractor.extract(route_code, "src/app/api/users/route.ts")

    jsts_auth = JsTsAuthExtractor()
    # Middleware extraction
    p_mid, ep_mid, req_mid, f_mid, fl_mid = jsts_auth.extract(
        middleware_code, "src/middleware.ts", endpoints
    )
    assert any(p.name == "Next.js Auth Middleware" for p in p_mid)

    # Route extraction with middleware matchers
    p_rt, ep_rt, req_rt, f_rt, fl_rt = jsts_auth.extract(
        route_code, "src/app/api/users/route.ts", endpoints
    )
    assert len(ep_rt) == 1
    assert ep_rt[0].protection_status == "protected"
    assert "session" in ep_rt[0].mechanisms

    # NextAuth config extraction
    p_na, ep_na, req_na, f_na, fl_na = jsts_auth.extract(
        nextauth_config_code, "src/auth.ts", []
    )
    assert any(p.name == "NextAuth.js" for p in p_na)
    na_prov = next(p for p in p_na if p.name == "NextAuth.js")
    assert "github" in na_prov.details.get("providers", [])
    assert "google" in na_prov.details.get("providers", [])


def test_frontend_auth_flows_extraction() -> None:
    frontend_code = """
import { signIn, signOut, useSession } from "next-auth/react";

export function LoginButton() {
    return (
        <button onClick={() => signIn("github")}>Sign In with GitHub</button>
    );
}

export function LogoutButton() {
    return (
        <button onClick={() => signOut()}>Sign Out</button>
    );
}

export function ApiCaller() {
    const callApi = async () => {
        const res = await fetch("/api/data", {
            headers: {
                "Authorization": "Bearer sample_token",
            },
        });
    };
}
"""
    jsts_auth = JsTsAuthExtractor()
    providers, protected_eps, reqs, findings, flows = jsts_auth.extract(
        frontend_code, "src/components/LoginButton.tsx", []
    )

    flow_types = {f.flow_type for f in flows}
    assert "login_flow" in flow_types
    assert "logout_flow" in flow_types
    assert "protected_call" in flow_types


def test_express_passport_and_middleware_extraction() -> None:
    code = """
const express = require('express');
const passport = require('passport');
const router = express.Router();

function checkRole(roles) {
    return (req, res, next) => next();
}

function verifyToken(req, res, next) {
    next();
}

router.get('/api/users', verifyToken, (req, res) => {
    res.json([]);
});

router.post('/api/admin/roles', verifyToken, checkRole(['admin']), (req, res) => {
    res.json({ success: true });
});
"""
    api_extractor = ApiExtractor()
    endpoints = api_extractor.extract(code, "server/routes.js")

    jsts_auth = JsTsAuthExtractor()
    providers, protected_eps, reqs, findings, flows = jsts_auth.extract(
        code, "server/routes.js", endpoints
    )

    eps_by_path = {e.route_path: e for e in protected_eps}
    assert "/api/users" in eps_by_path
    assert eps_by_path["/api/users"].protection_status == "protected"

    assert "/api/admin/roles" in eps_by_path
    assert eps_by_path["/api/admin/roles"].protection_status == "protected"
    assert "admin" in eps_by_path["/api/admin/roles"].roles_required


def test_secret_safeguard_scanner_sanitizes_value() -> None:
    sensitive_code = """
# Config file
JWT_SECRET = "super_secret_unmasked_key_that_must_never_leak_987654321"
API_KEY = "sk-live-abcdef1234567890abcdef123456"
"""
    scanner = SecretSafeguardScanner()
    findings = scanner.scan(sensitive_code, "config/secrets.py")

    assert len(findings) == 2
    for f in findings:
        assert f.category == "hardcoded_secret_indicator"
        assert f.severity == "high"
        # CRITICAL ASSERTION: The real secret string must NEVER be present anywhere in the finding!
        assert "super_secret_unmasked_key" not in f.evidence
        assert "super_secret_unmasked_key" not in f.message
        assert "sk-live-abcdef" not in f.evidence
        assert "***REDACTED***" in f.evidence


def test_adversarial_and_empty_syntax_handling() -> None:
    extractor = AuthFlowExtractor()
    empty_files = {
        "app/empty.py": "",
        "src/empty.ts": "",
        "app/broken.py": "def syntax error !!! :::",
    }
    providers, protected_eps, reqs, roles_perms, flows, findings = extractor.extract(
        empty_files, []
    )
    assert isinstance(providers, list)
    assert isinstance(protected_eps, list)
    assert isinstance(reqs, list)
    assert isinstance(roles_perms, list)
    assert isinstance(flows, list)
    assert isinstance(findings, list)
