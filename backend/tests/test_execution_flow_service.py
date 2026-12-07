from __future__ import annotations

import uuid
from pathlib import Path

from app.services.architecture.execution_flow_service import (
    BoundedExecutionFlowCache,
    ExecutionFlowService,
    RepositoryExecutionFlowIndex,
)


def test_execution_flow_service_build_index(tmp_path: Path):
    service = ExecutionFlowService(storage_root=tmp_path)
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    files = {
        "app/main.py": """
import os
import subprocess

if __name__ == "__main__":
    param = os.environ.get("TARGET")
    subprocess.run(f"ping {param}", shell=True)
""",
        "app/utils.py": """
def helper():
    return 42
""",
    }

    index = service.build_index_from_files(
        repository_id=repo_id,
        graph_id=graph_id,
        files_dict=files,
    )

    assert isinstance(index, RepositoryExecutionFlowIndex)
    overview = index.get_overview()

    assert overview["repository_id"] == str(repo_id)
    assert overview["graph_id"] == str(graph_id)
    assert overview["total_entry_points"] >= 1
    assert overview["total_call_edges"] >= 1
    assert overview["total_sources"] >= 1
    assert overview["total_sinks"] >= 1
    assert overview["total_diagnostics"] >= 1

    # Verify query methods
    eps, total_eps, trunc_eps = index.list_entry_points(entry_type="cli")
    assert total_eps >= 1
    assert not trunc_eps
    assert eps[0].entry_type == "cli"

    calls, total_calls, trunc_calls = index.list_call_edges(is_external=True)
    assert total_calls >= 1

    flows, total_flows, trunc_flows = index.list_data_flows()
    assert total_flows >= 1
    first_flow = flows[0]
    detail = index.get_flow_detail(first_flow.flow_id)
    assert detail is not None
    assert detail.flow_id == first_flow.flow_id

    diags, total_diags, trunc_diags = index.list_diagnostics(severity="critical")
    assert total_diags >= 1
    assert diags[0].category == "command_injection_risk"


def test_bounded_execution_cache_lru_and_invalidation():
    cache = BoundedExecutionFlowCache(max_entries=3)
    repo_id = uuid.uuid4()
    graph_ids = [uuid.uuid4() for _ in range(4)]

    # Put 3 items
    for gid in graph_ids[:3]:
        dummy_index = RepositoryExecutionFlowIndex(
            repository_id=repo_id,
            graph_id=gid,
            entry_points=[],
            call_edges=[],
            sources=[],
            sinks=[],
            flows=[],
            diagnostics=[],
        )
        cache.put(repo_id, gid, dummy_index)

    assert cache.get(repo_id, graph_ids[0]) is not None
    assert cache.get(repo_id, graph_ids[1]) is not None
    assert cache.get(repo_id, graph_ids[2]) is not None

    # Adding 4th item evicts graph_ids[0] (or least recently used)
    # Notice we accessed 0, 1, 2 in order, so 0 is least recently used
    dummy_index4 = RepositoryExecutionFlowIndex(
        repository_id=repo_id,
        graph_id=graph_ids[3],
        entry_points=[],
        call_edges=[],
        sources=[],
        sinks=[],
        flows=[],
        diagnostics=[],
    )
    cache.put(repo_id, graph_ids[3], dummy_index4)

    # Cache length must remain <= 3
    assert len(cache._cache) == 3

    # Invalidate repository
    cache.invalidate_repository(repo_id)
    assert len(cache._cache) == 0

    # Invalidate all
    cache.put(repo_id, graph_ids[0], dummy_index)
    assert len(cache._cache) == 1
    cache.invalidate()
    assert len(cache._cache) == 0
