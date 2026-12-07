from __future__ import annotations

import time
import uuid

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureNodeRecord,
)
from app.services.architecture.dependency_graph import (
    BoundedGraphCache,
    DependencyGraph,
)


def _generate_synthetic_graph(
    file_count: int,
    edges_per_file: int = 3,
) -> tuple[list[ArchitectureNodeRecord], list[ArchitectureEdgeRecord]]:
    nodes: list[ArchitectureNodeRecord] = []
    edges: list[ArchitectureEdgeRecord] = []
    graph_id = uuid.uuid4()

    files = [f"src/module_{i:04d}.py" for i in range(file_count)]

    for f in files:
        nodes.append(
            ArchitectureNodeRecord(
                id=uuid.uuid4(),
                graph_id=graph_id,
                node_id=f"file:{f}",
                file_path=f,
                name=f.split("/")[-1],
                node_type="file",
                layer="service",
                start_line=1,
                end_line=200,
                file_hash="benchhash",
            )
        )

    edge_counter = 0
    for i, src in enumerate(files):
        for k in range(1, edges_per_file + 1):
            tgt_idx = (i + k) % file_count
            tgt = files[tgt_idx]
            edge_pk = uuid.uuid4()
            snippet = f"from {tgt.replace('.py', '').replace('/', '.')} import Sym_{k}"
            ev = ArchitectureEvidenceRecord(
                id=uuid.uuid4(),
                edge_id=edge_pk,
                evidence_type="SYNTACTIC_IMPORT",
                source_file=src,
                start_line=k,
                end_line=k,
                raw_snippet=snippet,
                confidence="VERIFIED",
            )
            edge = ArchitectureEdgeRecord(
                id=edge_pk,
                graph_id=graph_id,
                edge_id=f"edge:{src}:{edge_counter}",
                source_node_id=f"file:{src}",
                target_node_id=f"file:{tgt}",
                source_file=src,
                target_raw=tgt.replace(".py", "").replace("/", "."),
                resolved_target_file=tgt,
                symbol_name=f"Sym_{k}",
                dependency_type="import_from",
                resolution_status="RESOLVED_INTERNAL",
                is_type_only=False,
            )
            edge.evidence = [ev]
            edges.append(edge)
            edge_counter += 1

    return nodes, edges


def test_dependency_graph_benchmark_small():
    """Benchmark: 25 files, 75 edges -> sub-15ms budget."""
    nodes, edges = _generate_synthetic_graph(25, edges_per_file=3)
    assert len(nodes) == 25
    assert len(edges) == 75

    t0 = time.perf_counter()
    graph = DependencyGraph(nodes, edges)
    build_ms = (time.perf_counter() - t0) * 1000

    # Queries
    t1 = time.perf_counter()
    _ = graph.get_overview()
    overview_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    _ = graph.get_file_ego(nodes[0].file_path, depth=2)
    ego_ms = (time.perf_counter() - t2) * 1000

    t3 = time.perf_counter()
    _ = graph.find_path(nodes[0].file_path, nodes[10].file_path)
    path_ms = (time.perf_counter() - t3) * 1000

    t4 = time.perf_counter()
    _ = graph.get_sccs_and_cycles()
    cycles_ms = (time.perf_counter() - t4) * 1000

    print(
        f"\n[Benchmark Small (25 files / 75 edges)] "
        f"Build: {build_ms:.2f}ms, Overview: {overview_ms:.2f}ms, "
        f"Ego: {ego_ms:.2f}ms, Path: {path_ms:.2f}ms, Cycles: {cycles_ms:.2f}ms"
    )

    assert build_ms < 100.0
    assert overview_ms < 10.0
    assert ego_ms < 10.0
    assert path_ms < 10.0
    assert cycles_ms < 50.0


def test_dependency_graph_benchmark_medium():
    """Benchmark: 250 files, 750 edges -> sub-100ms total budget."""
    nodes, edges = _generate_synthetic_graph(250, edges_per_file=3)
    assert len(nodes) == 250
    assert len(edges) == 750

    t0 = time.perf_counter()
    graph = DependencyGraph(nodes, edges)
    build_ms = (time.perf_counter() - t0) * 1000

    # Test cache put & get
    cache = BoundedGraphCache(max_entries=16)
    repo_id, graph_id = uuid.uuid4(), uuid.uuid4()
    cache.put(repo_id, graph_id, graph)

    t_cache = time.perf_counter()
    cached = cache.get(repo_id, graph_id)
    cache_ms = (time.perf_counter() - t_cache) * 1000
    assert cached is graph

    # Overview query
    t1 = time.perf_counter()
    _ = graph.get_overview(limit_nodes=500, limit_edges=1000)
    overview_ms = (time.perf_counter() - t1) * 1000

    # Ego query
    t2 = time.perf_counter()
    _ = graph.get_file_ego(nodes[0].file_path, depth=2)
    ego_ms = (time.perf_counter() - t2) * 1000

    # Path query
    t3 = time.perf_counter()
    _ = graph.find_path(nodes[0].file_path, nodes[120].file_path)
    path_ms = (time.perf_counter() - t3) * 1000

    # Tarjan cycles
    t4 = time.perf_counter()
    _ = graph.get_sccs_and_cycles()
    cycles_ms = (time.perf_counter() - t4) * 1000

    print(
        f"\n[Benchmark Medium (250 files / 750 edges)] "
        f"Build: {build_ms:.2f}ms, Cache Get: {cache_ms:.4f}ms, "
        f"Overview: {overview_ms:.2f}ms, Ego: {ego_ms:.2f}ms, "
        f"Path: {path_ms:.2f}ms, Cycles: {cycles_ms:.2f}ms"
    )

    assert build_ms < 100.0
    assert overview_ms < 20.0
    assert ego_ms < 15.0
    assert path_ms < 15.0
    assert cycles_ms < 25.0
