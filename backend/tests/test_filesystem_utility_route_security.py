from unittest.mock import MagicMock

import pytest

FILESYSTEM_ROUTES = (
    ("/api/v1/embedding/create", "post"),
    ("/api/v1/chunking/create", "post"),
    ("/api/v1/parser/scan", "post"),
    ("/api/v1/parser/", "get"),
)


@pytest.mark.parametrize(("path", "method"), FILESYSTEM_ROUTES)
def test_filesystem_utility_routes_are_not_public(client, path, method):
    if method == "post":
        response = client.post(path, json={"repository_path": "C:/sensitive/repository"})
    else:
        response = client.get(path)

    assert response.status_code == 404


@pytest.mark.parametrize(
    "repository_path",
    [
        "../outside-project",
        "../../../../Windows/System32",
        "C:\\Users\\Public\\Documents",
        r"..\..\outside-tenant\repo",
        "storage/repositories/missing-repository",
        "",
    ],
)
@pytest.mark.parametrize(
    "path",
    (
        "/api/v1/embedding/create",
        "/api/v1/chunking/create",
        "/api/v1/parser/scan",
    ),
)
def test_path_inputs_cannot_reach_filesystem_handlers(client, path, repository_path, tmp_path):
    marker = tmp_path / "outside-marker.txt"
    marker.write_text("untouched", encoding="utf-8")

    response = client.post(path, json={"repository_path": repository_path})

    assert response.status_code == 404
    assert marker.read_text(encoding="utf-8") == "untouched"


def test_symlink_escape_path_cannot_reach_filesystem_handlers(client, tmp_path):
    approved_root = tmp_path / "approved-repository"
    approved_root.mkdir()
    outside_target = tmp_path / "private.txt"
    outside_target.write_text("private sentinel", encoding="utf-8")
    escape_link = approved_root / "escape.py"
    try:
        escape_link.symlink_to(outside_target)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this host.")

    response = client.post(
        "/api/v1/parser/scan",
        json={"repository_path": str(approved_root)},
    )

    assert response.status_code == 404
    assert outside_target.read_text(encoding="utf-8") == "private sentinel"


@pytest.mark.parametrize(
    "auth_headers",
    [None, {"Authorization": "Bearer invalid"}, {"X-GitHub-User-Id": "spoofed"}],
)
@pytest.mark.parametrize(
    "path",
    (
        "/api/v1/embedding/create",
        "/api/v1/chunking/create",
        "/api/v1/parser/scan",
    ),
)
def test_auth_headers_do_not_restore_removed_utility_routes(client, path, auth_headers):
    headers = auth_headers or {}
    response = client.post(
        path,
        json={
            "repository_path": "storage/repositories/another-tenant",
            "repository_id": "another-tenant/repository",
        },
        headers=headers,
    )

    assert response.status_code == 404


def test_filesystem_route_table_has_no_aliases(client):
    exposed = {
        (route.path, method.lower())
        for route in client.app.routes
        for method in getattr(route, "methods", set())
        if route.path.startswith(("/api/v1/embedding", "/api/v1/chunking", "/api/v1/parser"))
    }

    assert exposed == set()


def test_removed_routes_never_invoke_filesystem_or_index_services(client, monkeypatch):
    from app.api.v1 import chunking, embedding, parser

    chunker = MagicMock()
    embedder = MagicMock()
    scanner = MagicMock()
    monkeypatch.setattr(chunking.chunk_service, "create_chunks", chunker)
    monkeypatch.setattr(embedding.embedding_service, "create_embeddings", embedder)
    monkeypatch.setattr(parser.parser, "get_source_files", scanner)

    assert client.post(
        "/api/v1/chunking/create", json={"repository_path": "../outside"}
    ).status_code == 404
    assert client.post(
        "/api/v1/embedding/create", json={"repository_path": "../outside"}
    ).status_code == 404
    response = client.post(
        "/api/v1/parser/scan", json={"repository_path": "../outside"}
    )
    assert response.status_code == 404

    # The route table excludes these handlers, so requests cannot reach their service call chain.
    chunker.assert_not_called()
    embedder.assert_not_called()
    scanner.assert_not_called()
