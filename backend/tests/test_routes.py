from collections import Counter

from fastapi.routing import APIRoute

from app.main import app


def _collect_method_paths(routes, prefix: str = "") -> list[tuple[str, str]]:
    collected: list[tuple[str, str]] = []
    for route in routes:
        if isinstance(route, APIRoute):
            full_path = f"{prefix}{route.path}"
            for method in route.methods - {"HEAD", "OPTIONS"}:
                collected.append((method, full_path))
        elif hasattr(route, "original_router") and hasattr(route, "include_context"):
            nested_prefix = f"{prefix}{route.include_context.prefix}"
            collected.extend(
                _collect_method_paths(route.original_router.routes, nested_prefix)
            )
    return collected


def test_no_duplicate_api_routes():
    method_paths = _collect_method_paths(app.routes)
    counts = Counter(method_paths)
    duplicates = {k: v for k, v in counts.items() if v > 1}
    assert duplicates == {}, f"Duplicate route registrations found: {duplicates}"

    assert counts[("POST", "/api/v1/chat")] == 1
    assert counts[("GET", "/api/v1/chat/")] == 1
    assert counts[("POST", "/api/v1/search")] == 1
    assert counts[("GET", "/api/v1/search/")] == 1
    assert counts[("GET", "/api/v1/search/debug/{repository_name}")] == 1
    assert counts[("GET", "/health")] == 1


def test_openapi_schema_loads_and_contains_expected_paths(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "post" in paths["/api/v1/chat"]
    assert "post" in paths["/api/v1/search"]
    assert "get" in paths["/api/v1/search/debug/{repository_name}"]
