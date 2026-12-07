from __future__ import annotations

import uuid

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureNodeRecord,
)
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.database_schema_extractor import DatabaseModel, ModelRelationship
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.architecture.dependency_graph import DependencyGraph
from app.services.architecture.execution_flow_extractor import FunctionCallEdge
from app.services.architecture.execution_flow_service import RepositoryExecutionFlowIndex
from app.services.architecture.impact_analysis_service import (
    BoundedImpactCache,
    CrossFileImpactEngine,
)


def _build_test_graph():
    # 3 files: a.py -> b.py -> c.py (a imports b, b imports c)
    # Plus d.py imports b.py as well (b has fan-in = 2)
    nodes = [
        ArchitectureNodeRecord(
            node_id="n:a.py", file_path="a.py", name="a.py", node_type="file", layer="service"
        ),
        ArchitectureNodeRecord(
            node_id="n:b.py", file_path="b.py", name="b.py", node_type="file", layer="service"
        ),
        ArchitectureNodeRecord(
            node_id="n:c.py", file_path="c.py", name="c.py", node_type="file", layer="util"
        ),
        ArchitectureNodeRecord(
            node_id="n:d.py", file_path="d.py", name="d.py", node_type="file", layer="api"
        ),
    ]

    edges = [
        # a -> b
        ArchitectureEdgeRecord(
            edge_id="e:a-b",
            source_node_id="n:a.py",
            target_node_id="n:b.py",
            source_file="a.py",
            target_raw="b",
            resolved_target_file="b.py",
            resolution_status="RESOLVED_INTERNAL",
            evidence=[
                ArchitectureEvidenceRecord(
                    id=uuid.uuid4(),
                    source_file="a.py",
                    start_line=1,
                    end_line=1,
                    raw_snippet="import b",
                )
            ],
        ),
        # b -> c
        ArchitectureEdgeRecord(
            edge_id="e:b-c",
            source_node_id="n:b.py",
            target_node_id="n:c.py",
            source_file="b.py",
            target_raw="c",
            resolved_target_file="c.py",
            resolution_status="RESOLVED_INTERNAL",
            evidence=[
                ArchitectureEvidenceRecord(
                    id=uuid.uuid4(),
                    source_file="b.py",
                    start_line=1,
                    end_line=1,
                    raw_snippet="import c",
                )
            ],
        ),
        # d -> b
        ArchitectureEdgeRecord(
            edge_id="e:d-b",
            source_node_id="n:d.py",
            target_node_id="n:b.py",
            source_file="d.py",
            target_raw="b",
            resolved_target_file="b.py",
            resolution_status="RESOLVED_INTERNAL",
            evidence=[
                ArchitectureEvidenceRecord(
                    id=uuid.uuid4(),
                    source_file="d.py",
                    start_line=1,
                    end_line=1,
                    raw_snippet="import b",
                )
            ],
        ),
    ]

    return DependencyGraph(nodes=nodes, edges=edges)


def test_file_impact_direct_and_transitive():
    graph = _build_test_graph()

    # If c.py is modified:
    # b.py imports c.py directly (depth 1)
    # a.py imports b.py (transitive, depth 2)
    # d.py imports b.py (transitive, depth 2)
    decl = ExtractedDeclaration(
        declaration_id="decl:c_helper",
        name="c_helper",
        qualified_name="c.c_helper",
        declaration_type="function",
        file_path="c.py",
        start_line=5,
        end_line=10,
    )

    engine = CrossFileImpactEngine(dep_graph=graph, declarations=[decl])
    res = engine.analyze_file_impact("c.py", max_depth=3)

    assert res.target_file == "c.py"
    assert res.total_impacted >= 3

    # Direct dependent
    direct_files = [
        e.name for e in res.impacted_entities if e.entity_type == "file" and e.depth == 1
    ]
    assert "b.py" in direct_files

    # Transitive dependents at depth 2
    trans_files = [
        e.name for e in res.impacted_entities if e.entity_type == "file" and e.depth == 2
    ]
    assert "a.py" in trans_files
    assert "d.py" in trans_files

    # Local declaration included
    decls = [e for e in res.impacted_entities if e.entity_type == "declaration"]
    assert any(d.name == "c_helper" for d in decls)


def test_declaration_impact_and_callers():
    graph = _build_test_graph()

    decl_target = ExtractedDeclaration(
        declaration_id="decl:process_order",
        name="process_order",
        qualified_name="b.process_order",
        declaration_type="function",
        file_path="b.py",
        start_line=10,
        end_line=20,
    )

    # Call edge: a.py:run_job -> b.py:process_order
    call_edge = FunctionCallEdge(
        call_id="call:1",
        caller_file="a.py",
        caller_name="run_job",
        callee_name="process_order",
        callee_file="b.py",
        line_number=15,
        evidence="process_order()",
    )

    exec_idx = RepositoryExecutionFlowIndex(
        repository_id=uuid.uuid4(),
        graph_id=uuid.uuid4(),
        entry_points=[],
        call_edges=[call_edge],
        sources=[],
        sinks=[],
        flows=[],
        diagnostics=[],
    )

    engine = CrossFileImpactEngine(
        dep_graph=graph,
        declarations=[decl_target],
        exec_index=exec_idx,
    )

    res = engine.analyze_declaration_impact("decl:process_order", max_depth=2)
    assert res.target_name == "process_order"
    callers = [e for e in res.impacted_entities if e.relationship == "calls_function"]
    assert len(callers) >= 1
    assert callers[0].name == "run_job"
    assert callers[0].file_path == "a.py"


def test_api_impact_analysis():
    graph = _build_test_graph()

    ep = DiscoveredEndpoint(
        endpoint_id="ep:orders_get",
        http_method="GET",
        route_path="/api/orders",
        handler_name="get_orders",
        handler_declaration_id="decl:get_orders",
        file_path="d.py",
        start_line=10,
        end_line=25,
        framework="FastAPI",
    )

    decl_handler = ExtractedDeclaration(
        declaration_id="decl:get_orders",
        name="get_orders",
        qualified_name="d.get_orders",
        declaration_type="function",
        file_path="d.py",
        start_line=10,
        end_line=25,
    )

    engine = CrossFileImpactEngine(
        dep_graph=graph,
        declarations=[decl_handler],
        endpoints=[ep],
    )

    res = engine.analyze_api_impact("ep:orders_get", max_depth=2)
    assert "GET /api/orders" in res.target_name
    handlers = [e for e in res.impacted_entities if e.relationship == "handler_implementation"]
    assert len(handlers) == 1
    assert handlers[0].name == "get_orders"


def test_model_impact_and_relationships():
    graph = _build_test_graph()

    user_model = DatabaseModel(
        model_id="m:user",
        model_name="User",
        table_name="users",
        file_path="b.py",
        start_line=5,
        end_line=15,
        orm_framework="SQLAlchemy",
        relationships=(
            ModelRelationship(
                relationship_name="orders",
                source_model="User",
                target_model="Order",
                relationship_type="one_to_many",
            ),
        ),
    )

    order_model = DatabaseModel(
        model_id="m:order",
        model_name="Order",
        table_name="orders",
        file_path="c.py",
        start_line=8,
        end_line=18,
        orm_framework="SQLAlchemy",
    )

    endpoint = DiscoveredEndpoint(
        endpoint_id="ep:users",
        http_method="GET",
        route_path="/api/users",
        handler_name="get_users",
        handler_declaration_id="decl:get_users",
        file_path="d.py",
        start_line=10,
        end_line=20,
        framework="FastAPI",
    )

    engine = CrossFileImpactEngine(
        dep_graph=graph,
        models=[user_model, order_model],
        endpoints=[endpoint],
    )

    res = engine.analyze_model_impact("User", max_depth=2)
    assert res.target_name == "User"

    related_models = [
        e for e in res.impacted_entities if e.relationship == "foreign_key_relation"
    ]
    assert len(related_models) == 1
    assert related_models[0].name == "Order"

    related_eps = [
        e for e in res.impacted_entities if e.relationship == "exposes_model"
    ]
    assert len(related_eps) == 1
    assert related_eps[0].name == "GET /api/users"


def test_impact_summary_and_diagnostics():
    graph = _build_test_graph()
    engine = CrossFileImpactEngine(dep_graph=graph)

    summary = engine.generate_impact_summary(
        repository_id="repo-1",
        graph_id="graph-1",
    )
    assert summary.total_files == 4
    # b.py has the highest fan-in (imported by a.py and d.py -> fan_in = 2)
    assert summary.max_fan_in_file == "b.py"
    assert summary.max_fan_in == 2

    diags = engine.generate_diagnostics()
    assert isinstance(diags, list)


def test_bounded_impact_cache_lru_and_invalidation():
    cache = BoundedImpactCache(max_entries=3)
    repo_id = uuid.uuid4()
    graph_ids = [uuid.uuid4() for _ in range(4)]

    for gid in graph_ids[:3]:
        cache.put(repo_id, gid, f"data-{gid}")

    assert cache.get(repo_id, graph_ids[0]) is not None
    assert cache.get(repo_id, graph_ids[1]) is not None
    assert cache.get(repo_id, graph_ids[2]) is not None

    # Adding 4th item evicts least recently used
    cache.put(repo_id, graph_ids[3], "data-3")
    assert len(cache._cache) == 3

    # Invalidate repository
    cache.invalidate_repository(repo_id)
    assert len(cache._cache) == 0
