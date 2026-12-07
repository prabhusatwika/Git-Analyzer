from app.services.architecture.api_extractor import (
    ApiExtractor,
    JsTsApiExtractor,
    PythonApiExtractor,
    normalize_route_path,
)


def test_normalize_route_path():
    assert normalize_route_path("/users/<int:user_id>") == "/users/{user_id}"
    assert normalize_route_path("users/:id") == "/users/{id}"
    assert normalize_route_path("/api/posts/[slug]") == "/api/posts/{slug}"
    assert normalize_route_path("/api/files/[...path]") == "/api/files/{*path}"
    assert normalize_route_path("///api//v1///users//") == "/api/v1/users"
    assert normalize_route_path("/") == "/"
    assert normalize_route_path("<dynamic>") == "<dynamic>"


def test_fastapi_extraction():
    code = """
from fastapi import APIRouter, Depends, Security
from pydantic import BaseModel

router = APIRouter()

class UserPayload(BaseModel):
    name: str

@router.get("/users/{user_id}", response_model=UserResponse)
def get_user(user_id: int, limit: int = 10, db = Depends(get_db)):
    \"\"\"Retrieve user details.\"\"\"
    return {}

@router.post("/users", dependencies=[Depends(verify_auth)])
async def create_user(payload: UserPayload):
    return {}

@router.api_route("/multi", methods=["GET", "POST"])
def multi_handler():
    pass
"""
    extractor = PythonApiExtractor()
    endpoints = extractor.extract(code, "app/api/users.py")

    assert len(endpoints) == 4
    by_method_path = {(e.http_method, e.route_path): e for e in endpoints}

    # 1. GET /users/{user_id}
    assert ("GET", "/users/{user_id}") in by_method_path
    e1 = by_method_path[("GET", "/users/{user_id}")]
    assert e1.framework == "fastapi"
    assert e1.handler_name == "get_user"
    assert e1.response_schema == "UserResponse"
    assert e1.docstring == "Retrieve user details."
    assert e1.is_dynamic

    param_map = {p.name: p for p in e1.parameters}
    assert "user_id" in param_map
    assert param_map["user_id"].param_type == "path"
    assert "limit" in param_map
    assert param_map["limit"].param_type == "query"
    assert param_map["limit"].has_default
    assert "db" not in param_map  # filtered as middleware dependency

    # 2. POST /users
    assert ("POST", "/users") in by_method_path
    e2 = by_method_path[("POST", "/users")]
    assert e2.request_body_schema == "UserPayload"
    assert len(e2.auth_indicators) >= 1
    assert any("verify_auth" in a for a in e2.auth_indicators)

    # 3 & 4. GET & POST /multi
    assert ("GET", "/multi") in by_method_path
    assert ("POST", "/multi") in by_method_path


def test_flask_extraction():
    code = """
from flask import Flask
app = Flask(__name__)

@app.route("/items/<int:item_id>", methods=["GET", "PUT"])
@login_required
def item_detail(item_id):
    \"\"\"Item detail handler.\"\"\"
    return "ok"

@app.route("/status")
def status_check():
    return "healthy"
"""
    extractor = PythonApiExtractor()
    endpoints = extractor.extract(code, "app/routes.py")

    assert len(endpoints) == 3
    by_method_path = {(e.http_method, e.route_path): e for e in endpoints}

    # GET /items/{item_id}
    assert ("GET", "/items/{item_id}") in by_method_path
    e1 = by_method_path[("GET", "/items/{item_id}")]
    assert e1.framework == "flask"
    assert e1.is_dynamic
    assert any("login_required" in a for a in e1.auth_indicators)
    assert len(e1.parameters) == 1
    assert e1.parameters[0].name == "item_id"
    assert e1.parameters[0].param_type == "path"

    # PUT /items/{item_id}
    assert ("PUT", "/items/{item_id}") in by_method_path

    # GET /status (default method)
    assert ("GET", "/status") in by_method_path
    e3 = by_method_path[("GET", "/status")]
    assert not e3.is_dynamic


def test_django_rest_framework_extraction():
    code = """
from rest_framework import viewsets
from rest_framework.decorators import api_view, action, permission_classes
from rest_framework.permissions import IsAuthenticated

@api_view(["GET", "POST"])
@permission_classes([IsAuthenticated])
def ping_view(request):
    \"\"\"Ping view.\"\"\"
    return Response({})

class OrderViewSet(viewsets.ModelViewSet):
    permission_classes = [IsAuthenticated]
    serializer_class = OrderSerializer

    def get(self, request):
        return Response([])

    @action(detail=True, methods=["post"], url_path="cancel-order")
    def cancel(self, request, pk=None):
        pass
"""
    extractor = PythonApiExtractor()
    endpoints = extractor.extract(code, "orders/views.py")

    assert len(endpoints) == 4
    by_handler = {e.handler_name: e for e in endpoints}

    # Function view
    assert "ping_view" in by_handler
    f_ep = by_handler["ping_view"]
    assert f_ep.framework == "django_rest"
    assert any("IsAuthenticated" in a for a in f_ep.auth_indicators)

    # Class-based view get
    assert "OrderViewSet.get" in by_handler
    cb_ep = by_handler["OrderViewSet.get"]
    assert cb_ep.http_method == "GET"
    assert cb_ep.response_schema == "OrderSerializer"
    assert any("IsAuthenticated" in a for a in cb_ep.auth_indicators)

    # Custom action
    assert "OrderViewSet.cancel" in by_handler
    act_ep = by_handler["OrderViewSet.cancel"]
    assert act_ep.http_method == "POST"
    assert "/cancel-order" in act_ep.route_path
    assert act_ep.is_dynamic


def test_express_extraction():
    code = """
const express = require('express');
const router = express.Router();

router.get('/users/:userId', authenticateToken, (req, res) => {
    res.json({ id: req.params.userId });
});

router.post('/login', (req, res) => {
    res.send('ok');
});

// False positive check
axios.get('https://api.github.com/users');
fetch('/api/health');
"""
    extractor = JsTsApiExtractor()
    endpoints = extractor.extract(code, "src/routes/users.js")

    assert len(endpoints) == 2
    by_method_path = {(e.http_method, e.route_path): e for e in endpoints}

    assert ("GET", "/users/{userId}") in by_method_path
    e1 = by_method_path[("GET", "/users/{userId}")]
    assert e1.framework == "express"
    assert e1.is_dynamic
    assert len(e1.parameters) == 1
    assert e1.parameters[0].name == "userId"
    assert any("auth" in a.lower() for a in e1.auth_indicators)

    assert ("POST", "/login") in by_method_path
    e2 = by_method_path[("POST", "/login")]
    assert not e2.is_dynamic


def test_nextjs_app_router_extraction():
    code = """
import { NextResponse } from 'next/server';
import { auth } from '@/auth';

export async function GET(request: Request) {
    const session = await auth();
    return NextResponse.json({ ok: true });
}

export async function POST(request: Request) {
    return NextResponse.json({ created: true });
}
"""
    extractor = JsTsApiExtractor()
    endpoints = extractor.extract(code, "src/app/(dashboard)/api/analytics/[id]/route.ts")

    assert len(endpoints) == 2
    by_method = {e.http_method: e for e in endpoints}

    assert "GET" in by_method
    assert "POST" in by_method

    e_get = by_method["GET"]
    assert e_get.framework == "nextjs"
    assert e_get.route_path == "/api/analytics/{id}"
    assert e_get.is_dynamic
    assert any("auth" in a.lower() for a in e_get.auth_indicators)


def test_nextjs_pages_router_extraction():
    code = """
export default function handler(req, res) {
    if (req.method === 'POST') {
        res.status(201).json({ id: 1 });
    } else if (req.method === 'DELETE') {
        res.status(204).end();
    }
}
"""
    extractor = JsTsApiExtractor()
    endpoints = extractor.extract(code, "pages/api/items/[itemId].js")

    assert len(endpoints) == 2
    methods = {e.http_method for e in endpoints}
    assert methods == {"POST", "DELETE"}
    assert all(e.route_path == "/api/items/{itemId}" for e in endpoints)
    assert all(e.framework == "nextjs" for e in endpoints)


def test_dynamic_unresolved_route_warning():
    code = """
@app.route(BASE_PREFIX + "/dynamic")
def dynamic_handler():
    pass
"""
    extractor = PythonApiExtractor()
    endpoints = extractor.extract(code, "routes.py")

    assert len(endpoints) == 1
    ep = endpoints[0]
    assert ep.route_path == "<dynamic>"
    assert ep.warning is not None
    assert "Unresolved dynamic route path" in ep.warning


def test_unified_api_extractor_dispatcher():
    extractor = ApiExtractor()

    py_eps = extractor.extract('@app.get("/hello")\ndef hello(): pass', "hello.py")
    assert len(py_eps) == 1
    assert py_eps[0].route_path == "/hello"

    ts_eps = extractor.extract(
        "export async function GET() {}",
        "src/app/api/v1/ping/route.ts",
    )
    assert len(ts_eps) == 1
    assert ts_eps[0].http_method == "GET"

    unsupported = extractor.extract("CREATE TABLE users (id INT);", "schema.sql")
    assert len(unsupported) == 0
