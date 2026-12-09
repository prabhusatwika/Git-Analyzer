from __future__ import annotations

import threading
import uuid

import pytest

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureNodeRecord,
)
from app.services.architecture.dependency_graph import (
    BoundedGraphCache,
    DependencyGraph,
    EvidenceResolutionStatus,
    IterativeTarjanSCC,
    MappingStatus,
    deduplicate_edge_evidence,
    extract_bounded_sample_cycles,
    find_shortest_path,
    parse_js_ts_snippet,
    safe_normalize_python_snippet,
    traverse_dependencies,
    validate_and_canonicalize_path,
)

# ===========================================================================
# 1. Path Validation & Canonicalization (Strict 7-Step Sequence)
# ===========================================================================


class TestPathValidation:
    active_nodes = {
        "src/index.ts",
        "src/components/Button.tsx",
        "src/utils/helpers.ts",
        "app/main.py",
        "app/models.py",
        "folder with space/file name.py",
    }

    def test_valid_posix_paths(self):
        assert (
            validate_and_canonicalize_path("src/index.ts", self.active_nodes) == "src/index.ts"
        )
        assert (
            validate_and_canonicalize_path("app/main.py", self.active_nodes) == "app/main.py"
        )
        assert (
            validate_and_canonicalize_path(
                "folder with space/file name.py", self.active_nodes
            )
            == "folder with space/file name.py"
        )

    def test_backslash_normalization(self):
        assert (
            validate_and_canonicalize_path("src\\index.ts", self.active_nodes) == "src/index.ts"
        )

    def test_reject_empty_or_whitespace(self):
        with pytest.raises(ValueError, match="empty or whitespace"):
            validate_and_canonicalize_path("", self.active_nodes)
        with pytest.raises(ValueError, match="empty or whitespace"):
            validate_and_canonicalize_path("   ", self.active_nodes)

    def test_reject_null_bytes(self):
        with pytest.raises(ValueError, match="null bytes"):
            validate_and_canonicalize_path("src/index\x00.ts", self.active_nodes)

    def test_reject_absolute_posix_path(self):
        with pytest.raises(ValueError, match="absolute POSIX"):
            validate_and_canonicalize_path("/etc/passwd", self.active_nodes)
        with pytest.raises(ValueError, match="absolute POSIX"):
            validate_and_canonicalize_path("/src/index.ts", self.active_nodes)

    def test_reject_windows_drive_and_unc_paths(self):
        with pytest.raises(ValueError, match="Windows drive-prefixed or UNC"):
            validate_and_canonicalize_path("C:\\Windows\\System32", self.active_nodes)
        with pytest.raises(ValueError, match="Windows drive-prefixed or UNC"):
            validate_and_canonicalize_path("D:/git/repo", self.active_nodes)
        with pytest.raises(ValueError, match="Windows drive-prefixed or UNC"):
            validate_and_canonicalize_path("\\\\server\\share\\file.ts", self.active_nodes)

    def test_reject_repeated_separators(self):
        with pytest.raises(ValueError, match="repeated consecutive separators"):
            validate_and_canonicalize_path("src//index.ts", self.active_nodes)
        with pytest.raises(ValueError, match="repeated consecutive separators"):
            validate_and_canonicalize_path("src\\\\index.ts", self.active_nodes)

    def test_reject_path_traversal(self):
        with pytest.raises(ValueError, match="path traversal"):
            validate_and_canonicalize_path("../secret.py", self.active_nodes)
        with pytest.raises(ValueError, match="path traversal"):
            validate_and_canonicalize_path("src/../../etc", self.active_nodes)
        with pytest.raises(ValueError, match="path traversal"):
            validate_and_canonicalize_path("src/./index.ts", self.active_nodes)

    def test_nonexistent_file_raises_filenotfound(self):
        with pytest.raises(FileNotFoundError, match="not found in active"):
            validate_and_canonicalize_path("src/nonexistent.ts", self.active_nodes)


# ===========================================================================
# 2. Snippet Parsing & Normalization
# ===========================================================================


class TestSnippetParsing:
    def test_safe_normalize_python_snippet_direct(self):
        snippet = "from app.models import User, Item"
        stmts = safe_normalize_python_snippet(snippet)
        assert stmts is not None
        assert len(stmts) == 1
        assert len(stmts[0].names) == 2

    def test_safe_normalize_python_snippet_indented(self):
        snippet = "    import os\n    import sys"
        stmts = safe_normalize_python_snippet(snippet)
        assert stmts is not None
        assert len(stmts) == 2

    def test_safe_normalize_python_snippet_stripped_first_line(self):
        snippet = "from app.models import (\n    User,\n    Item,\n)"
        stmts = safe_normalize_python_snippet(snippet)
        assert stmts is not None
        assert len(stmts) == 1
        assert len(stmts[0].names) == 2

    def test_safe_normalize_python_snippet_syntax_error(self):
        snippet = "from app.models import def class"
        assert safe_normalize_python_snippet(snippet) is None

    def test_safe_normalize_python_snippet_empty(self):
        assert safe_normalize_python_snippet("") is None
        assert safe_normalize_python_snippet("   ") is None

    def test_parse_js_ts_snippet_default_and_named(self):
        snippet = "import React, { useState, useEffect } from 'react';"
        slots = parse_js_ts_snippet(snippet, "App.tsx")
        assert len(slots) == 3
        # All 3 belong to statement 0
        assert all(s.declaration_index == 0 for s in slots)
        assert slots[0].symbol_name == "default"
        assert slots[1].symbol_name == "useState"
        assert slots[2].symbol_name == "useEffect"

    def test_parse_js_ts_snippet_multiple_statements(self):
        snippet = "import { A } from './modA';\nimport { B } from './modB';"
        slots = parse_js_ts_snippet(snippet, "App.tsx")
        assert len(slots) == 2
        assert slots[0].declaration_index == 0
        assert slots[0].target_raw == "./modA"
        assert slots[1].declaration_index == 1
        assert slots[1].target_raw == "./modB"


# ===========================================================================
# 3. Evidence Deduplication
# ===========================================================================


class TestEvidenceDeduplication:
    def test_single_evidence_row(self):
        ev = ArchitectureEvidenceRecord(
            id=uuid.uuid4(),
            edge_id=uuid.uuid4(),
            evidence_type="SYNTACTIC_IMPORT",
            source_file="app/main.py",
            start_line=1,
            end_line=1,
            raw_snippet="import os",
            confidence="VERIFIED",
        )
        res, status = deduplicate_edge_evidence([ev])
        assert res == ev
        assert status == EvidenceResolutionStatus.RESOLVED

    def test_exact_duplicates_collapsed(self):
        ev1 = ArchitectureEvidenceRecord(
            id=uuid.uuid4(),
            edge_id=uuid.uuid4(),
            evidence_type="SYNTACTIC_IMPORT",
            source_file="app/main.py",
            start_line=1,
            end_line=1,
            raw_snippet="import os",
            confidence="VERIFIED",
        )
        ev2 = ArchitectureEvidenceRecord(
            id=uuid.uuid4(),
            edge_id=uuid.uuid4(),
            evidence_type="SYNTACTIC_IMPORT",
            source_file="app/main.py",
            start_line=1,
            end_line=1,
            raw_snippet="import os",
            confidence="VERIFIED",
        )
        res, status = deduplicate_edge_evidence([ev1, ev2])
        assert res == ev1
        assert status == EvidenceResolutionStatus.EXACT_DUPLICATE_COLLAPSED

    def test_conflicting_evidence_quarantined(self):
        ev1 = ArchitectureEvidenceRecord(
            id=uuid.uuid4(),
            edge_id=uuid.uuid4(),
            evidence_type="SYNTACTIC_IMPORT",
            source_file="app/main.py",
            start_line=1,
            end_line=1,
            raw_snippet="import os",
            confidence="VERIFIED",
        )
        ev2 = ArchitectureEvidenceRecord(
            id=uuid.uuid4(),
            edge_id=uuid.uuid4(),
            evidence_type="SYNTACTIC_IMPORT",
            source_file="app/main.py",
            start_line=10,
            end_line=10,
            raw_snippet="import sys",
            confidence="VERIFIED",
        )
        res, status = deduplicate_edge_evidence([ev1, ev2])
        assert res is None
        assert status == EvidenceResolutionStatus.CONFLICTING_EVIDENCE


# ===========================================================================
# 4. Declaration Identity Reconstruction & Slot Validation (Adversarial)
# ===========================================================================


def _create_node(node_id: str, file_path: str, layer: str = "service") -> ArchitectureNodeRecord:
    return ArchitectureNodeRecord(
        id=uuid.uuid4(),
        graph_id=uuid.uuid4(),
        node_id=node_id,
        file_path=file_path,
        name=file_path.split("/")[-1],
        node_type="file",
        layer=layer,
        start_line=1,
        end_line=100,
        file_hash="dummyhash",
    )


def _create_edge_with_evidence(
    source_file: str,
    target_raw: str,
    resolved_file: str,
    start_line: int,
    end_line: int,
    snippet: str,
    symbol_name: str | None = None,
    file_idx: int = 0,
    dep_type: str = "import",
) -> ArchitectureEdgeRecord:
    edge_pk = uuid.uuid4()
    ev = ArchitectureEvidenceRecord(
        id=uuid.uuid4(),
        edge_id=edge_pk,
        evidence_type="SYNTACTIC_IMPORT",
        source_file=source_file,
        start_line=start_line,
        end_line=end_line,
        raw_snippet=snippet,
        confidence="VERIFIED",
    )
    edge = ArchitectureEdgeRecord(
        id=edge_pk,
        graph_id=uuid.uuid4(),
        edge_id=f"edge:{source_file}:{file_idx}",
        source_node_id=f"file:{source_file}",
        target_node_id=f"file:{resolved_file}",
        source_file=source_file,
        target_raw=target_raw,
        resolved_target_file=resolved_file,
        symbol_name=symbol_name,
        dependency_type=dep_type,
        resolution_status="RESOLVED_INTERNAL",
        is_type_only=False,
    )
    edge.evidence = [ev]
    return edge


class TestDeclarationIdentityReconstruction:
    def test_python_multi_symbol_single_statement(self):
        """from app.models import User, Item -> 1 statement, 2 symbols, statement_count=1"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        snippet = "from app.models import User, Item"
        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "User", 0, "import_from"
        )
        edge2 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "Item", 1, "import_from"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1, edge2])
        assert len(graph.aggregated_edges) == 1
        agg = graph.aggregated_edges[0]
        assert agg.statement_count == 1
        assert agg.imported_symbol_count == 2
        assert agg.distinct_symbol_count == 2
        assert set(agg.symbols) == {"User", "Item"}
        assert len(agg.declaration_uids) == 1
        assert agg.declaration_uids[0] == "app/main.py:1-1:0"
        assert len(graph.quarantined_edges) == 0

    def test_python_multiple_distinct_statements(self):
        """Two separate statements on line 1 and line 5 -> statement_count=2"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1,
            "from app.models import User", "User", 0, "import_from"
        )
        edge2 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 5, 5,
            "from app.models import Item", "Item", 1, "import_from"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1, edge2])
        assert len(graph.aggregated_edges) == 1
        agg = graph.aggregated_edges[0]
        assert agg.statement_count == 2
        assert agg.imported_symbol_count == 2
        assert agg.distinct_symbol_count == 2
        assert len(agg.declaration_uids) == 2
        assert set(agg.declaration_uids) == {"app/main.py:1-1:0", "app/main.py:5-5:0"}

    def test_js_ts_default_and_named_in_single_statement(self):
        """import React, { useState, useEffect } from 'react' -> 1 statement, 3 symbols"""
        node_a = _create_node("file:src/App.tsx", "src/App.tsx", "ui")
        node_b = _create_node("file:src/react.ts", "src/react.ts", "util")

        snippet = "import React, { useState, useEffect } from 'react';"
        edge1 = _create_edge_with_evidence(
            "src/App.tsx", "react", "src/react.ts", 1, 1, snippet, "default", 0, "es_import"
        )
        edge2 = _create_edge_with_evidence(
            "src/App.tsx", "react", "src/react.ts", 1, 1, snippet, "useState", 1, "es_import"
        )
        edge3 = _create_edge_with_evidence(
            "src/App.tsx", "react", "src/react.ts", 1, 1, snippet, "useEffect", 2, "es_import"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1, edge2, edge3])
        assert len(graph.aggregated_edges) == 1
        agg = graph.aggregated_edges[0]
        assert agg.statement_count == 1
        assert agg.imported_symbol_count == 3
        assert agg.distinct_symbol_count == 3
        assert len(agg.declaration_uids) == 1
        assert agg.declaration_uids[0] == "src/App.tsx:1-1:0"

    def test_corrupted_slot_count_mismatch_quarantined(self):
        """Snippet declares 2 symbols, but only 1 edge provided -> SLOT_COUNT_MISMATCH quarantine"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        snippet = "from app.models import User, Item"
        # Only 1 edge provided for a 2-symbol statement
        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "User", 0, "import_from"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1])
        assert len(graph.aggregated_edges) == 0
        assert len(graph.quarantined_edges) == 1
        q = graph.quarantined_edges[0]
        assert q.reason == MappingStatus.SLOT_COUNT_MISMATCH.value
        assert q.edge_id == edge1.edge_id

    def test_corrupted_slot_attribute_mismatch_quarantined(self):
        """Snippet has User, but edge claims Admin -> SLOT_ATTRIBUTE_MISMATCH quarantine"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        snippet = "from app.models import User"
        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "Admin", 0, "import_from"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1])
        assert len(graph.aggregated_edges) == 0
        assert len(graph.quarantined_edges) == 1
        q = graph.quarantined_edges[0]
        assert q.reason == MappingStatus.SLOT_ATTRIBUTE_MISMATCH.value

    def test_corrupted_group_conflicting_snippets_quarantined(self):
        """Edges at same line span have conflicting snippets -> GROUP_EVIDENCE_CONFLICT"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1,
            "import os", "os", 0, "import"
        )
        edge2 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1,
            "import sys", "sys", 1, "import"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1, edge2])
        assert len(graph.aggregated_edges) == 0
        assert len(graph.quarantined_edges) == 2
        assert all(
            q.reason == MappingStatus.GROUP_EVIDENCE_CONFLICT.value
            for q in graph.quarantined_edges
        )

    def test_non_contiguous_index_sequence_quarantined(self):
        """Edge indices have gap (0 then 2) -> NON_CONTIGUOUS_INDEX_SEQUENCE"""
        node_a = _create_node("file:app/main.py", "app/main.py", "api")
        node_b = _create_node("file:app/models.py", "app/models.py", "model")

        snippet = "from app.models import User, Item"
        edge1 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "User", 0, "import_from"
        )
        edge2 = _create_edge_with_evidence(
            "app/main.py", "app.models", "app/models.py", 1, 1, snippet, "Item", 2, "import_from"
        )

        graph = DependencyGraph(nodes=[node_a, node_b], edges=[edge1, edge2])
        assert len(graph.aggregated_edges) == 0
        assert len(graph.quarantined_edges) == 2
        assert all(
            q.reason == MappingStatus.NON_CONTIGUOUS_INDEX_SEQUENCE.value
            for q in graph.quarantined_edges
        )


# ===========================================================================
# 5. Iterative Tarjan SCC & Cycle Detection
# ===========================================================================


class TestTarjanSCCAndCycles:
    def test_direct_two_node_cycle(self):
        adj = {"a.py": {"b.py"}, "b.py": {"a.py"}}
        tarjan = IterativeTarjanSCC(adj, ["a.py", "b.py"])
        sccs, loops = tarjan.compute()
        assert len(sccs) == 1
        assert sccs[0] == ["a.py", "b.py"]
        assert len(loops) == 0

        cycles = extract_bounded_sample_cycles(adj, sccs)
        assert len(cycles) == 1
        assert cycles[0] == ["a.py", "b.py", "a.py"]

    def test_self_loop(self):
        adj = {"a.py": {"a.py"}}
        tarjan = IterativeTarjanSCC(adj, ["a.py"])
        sccs, loops = tarjan.compute()
        assert len(sccs) == 0  # Non-trivial SCCs only contain size > 1
        assert loops == ["a.py"]

    def test_multi_node_cycle_and_dag(self):
        # a -> b -> c -> a, and d -> e (dag branch)
        adj = {
            "a.py": {"b.py"},
            "b.py": {"c.py"},
            "c.py": {"a.py", "d.py"},
            "d.py": {"e.py"},
            "e.py": set(),
        }
        tarjan = IterativeTarjanSCC(adj, ["a.py", "b.py", "c.py", "d.py", "e.py"])
        sccs, loops = tarjan.compute()
        assert len(sccs) == 1
        assert sccs[0] == ["a.py", "b.py", "c.py"]
        assert len(loops) == 0

        cycles = extract_bounded_sample_cycles(adj, sccs)
        assert len(cycles) == 1
        assert cycles[0] == ["a.py", "b.py", "c.py", "a.py"]

    def test_deep_graph_iterative_avoids_recursion_limit(self):
        """2,500 nodes in a cycle: would crash standard recursive DFS (recursion limit 1000)."""
        n = 2500
        nodes = [f"node_{i}.py" for i in range(n)]
        adj: dict[str, set[str]] = {}
        for i in range(n):
            adj[nodes[i]] = {nodes[(i + 1) % n]}

        tarjan = IterativeTarjanSCC(adj, nodes)
        sccs, loops = tarjan.compute()
        assert len(sccs) == 1
        assert len(sccs[0]) == n
        assert len(loops) == 0


# ===========================================================================
# 6. Dependency Traversal & Shortest Path
# ===========================================================================


class TestTraversalAndShortestPath:
    adj = {
        "a.py": {"b.py", "c.py"},
        "b.py": {"d.py"},
        "c.py": {"d.py", "e.py"},
        "d.py": {"f.py"},
        "e.py": set(),
        "f.py": set(),
        "isolated.py": set(),
    }

    def test_shortest_path_direct_and_multihop(self):
        assert find_shortest_path(self.adj, "a.py", "b.py") == ["a.py", "b.py"]
        path_to_f = find_shortest_path(self.adj, "a.py", "f.py")
        assert len(path_to_f) == 4  # e.g. a -> b -> d -> f
        assert path_to_f[0] == "a.py"
        assert path_to_f[-1] == "f.py"

    def test_shortest_path_same_node(self):
        assert find_shortest_path(self.adj, "a.py", "a.py") == ["a.py"]

    def test_shortest_path_unreachable(self):
        assert find_shortest_path(self.adj, "a.py", "isolated.py") == []
        assert find_shortest_path(self.adj, "isolated.py", "a.py") == []

    def test_traverse_dependencies_depth_bounded(self):
        # Depth 1 from a.py -> b.py, c.py
        d1 = traverse_dependencies(self.adj, "a.py", max_depth=1)
        assert set(d1.keys()) == {"b.py", "c.py"}
        assert d1["b.py"] == 1
        assert d1["c.py"] == 1

        # Depth 2 from a.py -> b, c, d, e
        d2 = traverse_dependencies(self.adj, "a.py", max_depth=2)
        assert set(d2.keys()) == {"b.py", "c.py", "d.py", "e.py"}
        assert d2["d.py"] == 2
        assert d2["e.py"] == 2


# ===========================================================================
# 7. Bounded LRU Graph Cache
# ===========================================================================


class TestBoundedGraphCache:
    def test_cache_put_get_and_invalidation(self):
        cache = BoundedGraphCache(max_entries=3)
        repo1 = uuid.uuid4()
        graph1 = uuid.uuid4()
        repo2 = uuid.uuid4()
        graph2 = uuid.uuid4()

        dummy_g1 = DependencyGraph([], [])
        dummy_g2 = DependencyGraph([], [])

        cache.put(repo1, graph1, dummy_g1)
        cache.put(repo2, graph2, dummy_g2)

        assert cache.get(repo1, graph1) is dummy_g1
        assert cache.get(repo2, graph2) is dummy_g2

        # Invalidate repo1
        cache.invalidate_repository(repo1)
        assert cache.get(repo1, graph1) is None
        assert cache.get(repo2, graph2) is dummy_g2

    def test_cache_lru_eviction(self):
        cache = BoundedGraphCache(max_entries=2)
        r1, g1 = uuid.uuid4(), uuid.uuid4()
        r2, g2 = uuid.uuid4(), uuid.uuid4()
        r3, g3 = uuid.uuid4(), uuid.uuid4()

        dg1 = DependencyGraph([], [])
        dg2 = DependencyGraph([], [])
        dg3 = DependencyGraph([], [])

        cache.put(r1, g1, dg1)
        cache.put(r2, g2, dg2)

        # Access r1 to make it most recently used
        assert cache.get(r1, g1) is dg1

        # Put r3 -> should evict r2 (least recently used)
        cache.put(r3, g3, dg3)

        assert cache.get(r1, g1) is dg1
        assert cache.get(r2, g2) is None
        assert cache.get(r3, g3) is dg3

    def test_cache_thread_safety(self):
        cache = BoundedGraphCache(max_entries=16)
        repo_id = uuid.uuid4()
        graph_id = uuid.uuid4()
        graph = DependencyGraph([], [])

        errors = []

        def worker():
            try:
                for _ in range(50):
                    cache.put(repo_id, graph_id, graph)
                    g = cache.get(repo_id, graph_id)
                    assert g is graph
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestSimplePythonImportFastPath:
    def test_fast_path_matches_ast_on_simple_imports(self):
        from app.services.architecture.dependency_graph import (
            _fast_parse_simple_python_from_import,
            safe_normalize_python_snippet,
        )

        for snippet, exp_mod, exp_sym in [
            ("from src.module_123 import Symbol", "src.module_123", "Symbol"),
            ("from os import path", "os", "path"),
            ("from pkg.sub_pkg import _helper_1", "pkg.sub_pkg", "_helper_1"),
        ]:
            fast = _fast_parse_simple_python_from_import(snippet)
            stmts = safe_normalize_python_snippet(snippet)
            assert fast is not None and len(fast) == 1
            assert stmts is not None and len(stmts) == 1
            slot = fast[0]
            assert slot.declaration_index == 0
            assert slot.target_raw == exp_mod
            assert slot.symbol_name == exp_sym
            assert slot.dependency_type == "import_from"

    def test_fast_path_rejects_non_simple_and_falls_back(self):
        from app.services.architecture.dependency_graph import (
            _fast_parse_simple_python_from_import,
        )

        non_simple = [
            "from pkg import Sym as Alias",
            "from pkg import A, B",
            "from pkg import (A)",
            "from .pkg import A",
            "from .. import A",
            "from pkg import A  # comment",
            "from pkg import A; import os",
            "from pkg import (\n    A,\n)",
            "from __future__ import annotations",
            "from class import def",
            "from pkg import async",
            "from 123bad import Sym",
            "import os",
        ]
        for snippet in non_simple:
            assert _fast_parse_simple_python_from_import(snippet) is None, snippet
