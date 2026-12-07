import threading
import uuid

from app.services.architecture.api_discovery_service import (
    ApiDiscoveryService,
    BoundedApiCache,
    RepositoryApiIndex,
)
from app.services.architecture.api_extractor import (
    DiscoveredEndpoint,
    EndpointParameter,
)
from app.services.architecture.declaration_extractor import (
    ExtractedDeclaration,
    ParameterInfo,
)


def _make_dummy_endpoint(
    file_path: str,
    method: str,
    path: str,
    handler_name: str,
    framework: str = "fastapi",
    start_line: int = 10,
    end_line: int = 20,
    is_dynamic: bool = False,
    is_duplicate: bool = False,
    warning: str | None = None,
    docstring: str | None = None,
) -> DiscoveredEndpoint:
    ep_id = f"{file_path}::{method}::{path}::{start_line}"
    return DiscoveredEndpoint(
        endpoint_id=ep_id,
        http_method=method,
        route_path=path,
        handler_name=handler_name,
        handler_declaration_id=None,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        framework=framework,
        parameters=(EndpointParameter(name="id", param_type="path"),),
        request_body_schema=None,
        response_schema=None,
        auth_indicators=("auth",),
        middlewares=(),
        docstring=docstring,
        is_dynamic=is_dynamic,
        is_duplicate=is_duplicate,
        warning=warning,
    )


def test_bounded_api_cache_lru_and_invalidation():
    cache = BoundedApiCache(max_entries=3)
    repo1 = uuid.uuid4()
    repo2 = uuid.uuid4()
    g1, g2, g3, g4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    idx1 = RepositoryApiIndex(repo1, g1, [])
    idx2 = RepositoryApiIndex(repo1, g2, [])
    idx3 = RepositoryApiIndex(repo2, g3, [])
    idx4 = RepositoryApiIndex(repo2, g4, [])

    cache.put(repo1, g1, idx1)
    cache.put(repo1, g2, idx2)
    cache.put(repo2, g3, idx3)

    assert cache.get(repo1, g1) is idx1
    assert cache.get(repo1, g2) is idx2
    assert cache.get(repo2, g3) is idx3

    # Access g1 so g2 becomes LRU
    _ = cache.get(repo1, g1)

    # Insert g4 -> g2 evicted
    cache.put(repo2, g4, idx4)
    assert cache.get(repo1, g2) is None
    assert cache.get(repo1, g1) is idx1
    assert cache.get(repo2, g3) is idx3
    assert cache.get(repo2, g4) is idx4

    # Invalidate repo1
    cache.invalidate_repository(repo1)
    assert cache.get(repo1, g1) is None
    assert cache.get(repo2, g3) is idx3

    # Clear
    cache.clear()
    assert cache.get(repo2, g3) is None


def test_bounded_api_cache_concurrency():
    cache = BoundedApiCache(max_entries=10)
    repo = uuid.uuid4()

    def worker(worker_id: int):
        for i in range(20):
            gid = uuid.uuid4()
            idx = RepositoryApiIndex(repo, gid, [])
            cache.put(repo, gid, idx)
            _ = cache.get(repo, gid)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(cache._cache) <= 10


def test_repository_api_index_filtering_and_summaries():
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    f1 = "app/api/users.py"
    f2 = "src/routes/items.js"

    eps = [
        _make_dummy_endpoint(
            f1, "GET", "/users", "list_users", "fastapi", 1, 10, docstring="List all users"
        ),
        _make_dummy_endpoint(f1, "POST", "/users", "create_user", "fastapi", 15, 25),
        _make_dummy_endpoint(
            f1, "GET", "/users/{id}", "get_user", "fastapi", 30, 40, is_dynamic=True
        ),
        _make_dummy_endpoint(f2, "GET", "/items", "getItems", "express", 1, 15),
        _make_dummy_endpoint(
            f2, "DELETE", "/items/{id}", "deleteItem", "express", 20, 30,
            is_dynamic=True, warning="Danger"
        ),
    ]

    index = RepositoryApiIndex(repo_id, graph_id, eps)

    # Summary
    summary = index.get_summary()
    assert summary["total_endpoints"] == 5
    assert summary["frameworks"] == {"express": 2, "fastapi": 3}
    assert summary["http_methods"] == {"DELETE": 1, "GET": 3, "POST": 1}
    assert summary["total_dynamic"] == 2
    assert summary["total_warnings"] == 1
    assert summary["files_count"] == 2

    # Filter by framework
    items, total, trunc = index.list_endpoints(framework="express")
    assert total == 2
    assert not trunc
    assert all(e.framework == "express" for e in items)

    # Filter by method
    items, total, _ = index.list_endpoints(http_method="GET")
    assert total == 3

    # Filter by file_path
    items, total, _ = index.list_endpoints(file_path=f1)
    assert total == 3

    # Search query
    items, total, _ = index.list_endpoints(query="deleteItem")
    assert total == 1
    assert items[0].handler_name == "deleteItem"

    items_doc, total_doc, _ = index.list_endpoints(query="List all users")
    assert total_doc == 1
    assert items_doc[0].handler_name == "list_users"

    # Pagination
    p1, tot, trunc = index.list_endpoints(limit=2, offset=0)
    assert tot == 5
    assert len(p1) == 2
    assert trunc

    p2, _, _ = index.list_endpoints(limit=2, offset=2)
    assert len(p2) == 2
    assert p1[0].endpoint_id != p2[0].endpoint_id

    # Lookup by endpoint_id
    first_ep = eps[0]
    lookup = index.get_endpoint(first_ep.endpoint_id)
    assert lookup is not None
    assert lookup.endpoint_id == first_ep.endpoint_id


def test_correlate_and_detect_duplicates():
    service = ApiDiscoveryService()

    file_a = "app/api/v1/auth.py"
    file_b = "app/api/v2/auth.py"

    raw_eps = [
        _make_dummy_endpoint(file_a, "POST", "/api/auth/login", "login_v1", "fastapi", 10, 20),
        _make_dummy_endpoint(file_b, "POST", "/api/auth/login", "login_v2", "fastapi", 15, 25),
    ]

    decl = ExtractedDeclaration(
        declaration_id=f"{file_a}::login_v1::function::10",
        name="login_v1",
        qualified_name="login_v1",
        declaration_type="function",
        file_path=file_a,
        start_line=10,
        end_line=20,
        parent_name=None,
        visibility="public",
        parameters=(ParameterInfo(name="credentials", type_annotation="CredentialsSchema"),),
        return_type="TokenResponse",
        decorators=(),
        docstring="Authenticate user.",
    )

    processed = service._correlate_and_detect_duplicates(raw_eps, [decl])
    assert len(processed) == 2

    # Verify duplicate detection
    assert processed[0].is_duplicate
    assert processed[1].is_duplicate
    assert "Duplicate route definition" in str(processed[0].warning)
    assert "Duplicate route definition" in str(processed[1].warning)

    # Verify declaration correlation on ep1
    ep1 = next(e for e in processed if e.file_path == file_a)
    assert ep1.handler_declaration_id == decl.declaration_id
    assert ep1.docstring == "Authenticate user."


def test_build_index_from_files_in_memory():
    service = ApiDiscoveryService()
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    files = {
        "app/main.py": """
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "ok"}
""",
        "src/app/api/ping/route.ts": """
export async function GET() {
    return new Response("pong");
}
""",
    }

    index = service.build_index_from_files(repo_id, graph_id, files, [])

    assert len(index.endpoints) == 2
    fw_set = {e.framework for e in index.endpoints}
    assert fw_set == {"fastapi", "nextjs"}

    # Cached
    cached = service.cache.get(repo_id, graph_id)
    assert cached is index
