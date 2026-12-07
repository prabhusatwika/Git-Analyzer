import threading
import uuid

from app.models.architecture import ArchitectureEdgeRecord
from app.services.architecture.declaration_extractor import (
    ExtractedDeclaration,
    ParameterInfo,
)
from app.services.architecture.declaration_service import (
    BoundedDeclarationCache,
    DeclarationMappingService,
    RepositoryDeclarationIndex,
)


def _make_dummy_declaration(
    file_path: str,
    name: str,
    decl_type: str = "function",
    parent_name: str | None = None,
    visibility: str = "public",
    start_line: int = 1,
    end_line: int = 10,
) -> ExtractedDeclaration:
    qname = f"{parent_name}.{name}" if parent_name else name
    decl_id = f"{file_path}::{qname}::{decl_type}::{start_line}"
    return ExtractedDeclaration(
        declaration_id=decl_id,
        name=name,
        qualified_name=qname,
        declaration_type=decl_type,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        parent_name=parent_name,
        visibility=visibility,
        parameters=(ParameterInfo(name="arg1"),),
        return_type="None",
        decorators=(),
        docstring="Docstring",
    )


# ===========================================================================
# Bounded Declaration Cache Tests
# ===========================================================================


def test_bounded_declaration_cache_lru_and_invalidation():
    cache = BoundedDeclarationCache(max_entries=3)

    repo1 = uuid.uuid4()
    repo2 = uuid.uuid4()
    g1, g2, g3, g4 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    idx1 = RepositoryDeclarationIndex(repo1, g1, [], [])
    idx2 = RepositoryDeclarationIndex(repo1, g2, [], [])
    idx3 = RepositoryDeclarationIndex(repo2, g3, [], [])
    idx4 = RepositoryDeclarationIndex(repo2, g4, [], [])

    cache.put(repo1, g1, idx1)
    cache.put(repo1, g2, idx2)
    cache.put(repo2, g3, idx3)

    assert cache.get(repo1, g1) is idx1
    assert cache.get(repo1, g2) is idx2
    assert cache.get(repo2, g3) is idx3

    # Access g1 so g2 becomes the least recently used
    _ = cache.get(repo1, g1)

    # Insert 4th entry -> g2 should be evicted
    cache.put(repo2, g4, idx4)
    assert cache.get(repo1, g2) is None
    assert cache.get(repo1, g1) is idx1
    assert cache.get(repo2, g3) is idx3
    assert cache.get(repo2, g4) is idx4

    # Invalidate repository 1
    cache.invalidate_repository(repo1)
    assert cache.get(repo1, g1) is None
    assert cache.get(repo2, g3) is idx3
    assert cache.get(repo2, g4) is idx4

    # Clear
    cache.clear()
    assert cache.get(repo2, g3) is None
    assert cache.get(repo2, g4) is None


def test_bounded_declaration_cache_concurrency():
    cache = BoundedDeclarationCache(max_entries=10)
    repo = uuid.uuid4()

    def worker(worker_id: int):
        for i in range(20):
            gid = uuid.uuid4()
            idx = RepositoryDeclarationIndex(repo, gid, [], [])
            cache.put(repo, gid, idx)
            _ = cache.get(repo, gid)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Should not raise errors or deadlock
    assert len(cache._cache) <= 10


# ===========================================================================
# Repository Declaration Index Tests
# ===========================================================================


def test_repository_declaration_index_summaries_and_filtering():
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    f1 = "app/services/auth.py"
    f2 = "app/models/user.py"

    decls = [
        _make_dummy_declaration(f1, "AuthService", "class", None, "public", 1, 50),
        _make_dummy_declaration(f1, "login", "method", "AuthService", "public", 5, 15),
        _make_dummy_declaration(f1, "_hash_pass", "method", "AuthService", "protected", 16, 25),
        _make_dummy_declaration(f1, "verify_token", "function", None, "public", 52, 60),
        _make_dummy_declaration(f2, "User", "class", None, "public", 1, 30),
        _make_dummy_declaration(f2, "UserRole", "enum", None, "public", 32, 40),
    ]

    index = RepositoryDeclarationIndex(repo_id, graph_id, decls, [])

    # Summary for f1
    s1 = index.get_file_summary(f1)
    assert s1.file_path == f1
    assert s1.total_declarations == 4
    assert s1.classes_count == 1
    assert s1.methods_count == 2
    assert s1.functions_count == 1
    assert s1.types_count == 0

    # Summary for f2
    s2 = index.get_file_summary(f2)
    assert s2.file_path == f2
    assert s2.total_declarations == 2
    assert s2.classes_count == 1
    assert s2.types_count == 1

    # Filter by file_path
    items, total, trunc = index.list_declarations(file_path=f1)
    assert total == 4
    assert not trunc
    assert all(d.file_path == f1 for d in items)

    # Filter by declaration_type
    items, total, _ = index.list_declarations(declaration_type="class")
    assert total == 2
    assert {d.name for d in items} == {"AuthService", "User"}

    # Filter by visibility
    items, total, _ = index.list_declarations(visibility="protected")
    assert total == 1
    assert items[0].name == "_hash_pass"

    # Substring search query
    items, total, _ = index.list_declarations(query="token")
    assert total == 1
    assert items[0].name == "verify_token"

    # Pagination
    items_p1, total, trunc = index.list_declarations(limit=2, offset=0)
    assert total == 6
    assert len(items_p1) == 2
    assert trunc

    items_p2, _, _ = index.list_declarations(limit=2, offset=2)
    assert len(items_p2) == 2
    assert items_p1[0].declaration_id != items_p2[0].declaration_id


def test_repository_declaration_index_connection_resolution():
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    caller_file = "app/api/auth.py"
    target_file = "app/services/auth.py"

    target_cls = _make_dummy_declaration(
        target_file, "AuthService", "class", None, "public", 1, 50
    )
    target_fn = _make_dummy_declaration(
        target_file, "verify_token", "function", None, "public", 52, 60
    )
    method_decl = _make_dummy_declaration(
        target_file, "login", "method", "AuthService", "public", 5, 15
    )

    decls = [target_cls, target_fn, method_decl]

    edges = [
        # Edge 1: Resolves to AuthService
        ArchitectureEdgeRecord(
            id=uuid.uuid4(),
            graph_id=graph_id,
            edge_id=f"edge:{caller_file}->{target_file}:1",
            source_node_id=f"file:{caller_file}",
            target_node_id=f"file:{target_file}",
            source_file=caller_file,
            target_raw=target_file,
            resolved_target_file=target_file,
            symbol_name="AuthService",
            dependency_type="import",
            resolution_status="RESOLVED_INTERNAL",
            is_type_only=False,
            meta_info='{"line_span": "5:5"}',
        ),
        # Edge 2: Resolves to verify_token
        ArchitectureEdgeRecord(
            id=uuid.uuid4(),
            graph_id=graph_id,
            edge_id=f"edge:{caller_file}->{target_file}:2",
            source_node_id=f"file:{caller_file}",
            target_node_id=f"file:{target_file}",
            source_file=caller_file,
            target_raw=target_file,
            resolved_target_file=target_file,
            symbol_name="verify_token",
            dependency_type="import",
            resolution_status="RESOLVED_INTERNAL",
            is_type_only=False,
            meta_info='{"line_span": "6:6"}',
        ),
        # Edge 3: Symbol is not a top-level declaration (method login) -> not matched
        ArchitectureEdgeRecord(
            id=uuid.uuid4(),
            graph_id=graph_id,
            edge_id=f"edge:{caller_file}->{target_file}:3",
            source_node_id=f"file:{caller_file}",
            target_node_id=f"file:{target_file}",
            source_file=caller_file,
            target_raw=target_file,
            resolved_target_file=target_file,
            symbol_name="login",
            dependency_type="import",
            resolution_status="RESOLVED_INTERNAL",
            is_type_only=False,
            meta_info='{"line_span": "7:7"}',
        ),
        # Edge 4: Edge without symbol_name -> ignored
        ArchitectureEdgeRecord(
            id=uuid.uuid4(),
            graph_id=graph_id,
            edge_id=f"edge:{caller_file}->{target_file}:4",
            source_node_id=f"file:{caller_file}",
            target_node_id=f"file:{target_file}",
            source_file=caller_file,
            target_raw=target_file,
            resolved_target_file=target_file,
            symbol_name=None,
            dependency_type="import",
            resolution_status="RESOLVED_INTERNAL",
            is_type_only=False,
            meta_info='{"line_span": "8:8"}',
        ),
    ]

    index = RepositoryDeclarationIndex(repo_id, graph_id, decls, edges)

    connections, total, trunc = index.list_connections()
    assert total == 2
    assert not trunc
    assert len(connections) == 2

    c_map = {c.symbol_name: c for c in connections}
    assert "AuthService" in c_map
    assert c_map["AuthService"].target_declaration_id == target_cls.declaration_id
    assert c_map["AuthService"].target_declaration_type == "class"
    assert c_map["AuthService"].line_span == "5:5"

    assert "verify_token" in c_map
    assert c_map["verify_token"].target_declaration_id == target_fn.declaration_id
    assert c_map["verify_token"].target_declaration_type == "function"
    assert c_map["verify_token"].line_span == "6:6"

    # Filter connections by source_file
    c_source, total_s, _ = index.list_connections(file_path=caller_file)
    assert total_s == 2

    # Filter connections by non-existent file
    c_empty, total_e, _ = index.list_connections(file_path="non/existent.py")
    assert total_e == 0


# ===========================================================================
# Declaration Mapping Service Tests
# ===========================================================================


def test_declaration_mapping_service_in_memory_build():
    service = DeclarationMappingService()
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    files = {
        "services/user.py": """
class UserService:
    def get_user(self, user_id: int):
        pass
""",
        "types/index.ts": """
export interface User {
    id: number;
    name: string;
}
""",
    }

    index = service.build_index_from_files(repo_id, graph_id, files, [])

    assert len(index.declarations_by_id) == 3
    # UserService, get_user, User
    names = {d.name for d in index.declarations_by_id.values()}
    assert "UserService" in names
    assert "get_user" in names
    assert "User" in names

    # Cached
    cached_index = service.cache.get(repo_id, graph_id)
    assert cached_index is index
