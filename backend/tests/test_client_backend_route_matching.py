import inspect
import uuid
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.schemas.architecture import ClientBackendRouteMatchSchema
from app.services.architecture.api_discovery_service import RepositoryApiIndex
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.execution_flow_extractor import ClientRequestEvidence
from app.services.architecture.execution_flow_service import (
    RepositoryExecutionFlowIndex,
    _route_paths_match,
    match_client_requests_to_routes,
)


def _request(
    repository_id: uuid.UUID,
    *,
    url: str | None = "/api/items",
    raw_url: str = '"/api/items"',
    method: str | None = "GET",
    resolution_status: str = "resolved",
    method_resolution_status: str = "resolved",
) -> ClientRequestEvidence:
    return ClientRequestEvidence(
        request_id="request-1",
        repository_id=str(repository_id),
        source_file="frontend/client.ts",
        line_number=12,
        enclosing_function="loadItems",
        client="fetch",
        http_method=method,
        method_resolution_status=method_resolution_status,
        raw_url_expression=raw_url,
        resolved_url=url,
        resolution_status=resolution_status,
        evidence="fetch(...) ",
    )


def _endpoint(
    *,
    method: str = "GET",
    path: str = "/api/items",
    endpoint_id: str = "endpoint-1",
    file_path: str = "backend/routes.py",
    handler: str = "list_items",
) -> DiscoveredEndpoint:
    return DiscoveredEndpoint(
        endpoint_id=endpoint_id,
        http_method=method,
        route_path=path,
        handler_name=handler,
        handler_declaration_id=None,
        file_path=file_path,
        start_line=25,
        end_line=31,
        framework="fastapi",
    )


def _indexes(
    request: ClientRequestEvidence,
    endpoint: DiscoveredEndpoint,
    *,
    repository_id: uuid.UUID | None = None,
    execution_graph_id: uuid.UUID | None = None,
    api_repository_id: uuid.UUID | None = None,
    api_graph_id: uuid.UUID | None = None,
    extra_endpoints: list[DiscoveredEndpoint] | None = None,
):
    repo_id = repository_id or uuid.UUID(request.repository_id)
    flow_graph = execution_graph_id or uuid.uuid4()
    api_repo = api_repository_id or repo_id
    api_graph = api_graph_id or flow_graph
    flow_index = RepositoryExecutionFlowIndex(
        repository_id=repo_id,
        graph_id=flow_graph,
        entry_points=[],
        call_edges=[],
        sources=[],
        sinks=[],
        flows=[],
        diagnostics=[],
        client_requests=[request],
    )
    api_index = RepositoryApiIndex(
        repository_id=api_repo,
        graph_id=api_graph,
        endpoints=[endpoint, *(extra_endpoints or [])],
    )
    return flow_index, api_index


def test_exact_method_and_path_match_preserves_both_source_locations():
    repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id, url="/api/items?active=true", raw_url='"/api/items?active=true"'),
        _endpoint(),
    )

    matches = match_client_requests_to_routes(flow, api)

    assert len(matches) == 1
    match = matches[0]
    assert match.repository_id == str(repo_id)
    assert match.graph_id == str(flow.graph_id)
    assert match.client_source_file == "frontend/client.ts"
    assert match.client_line_number == 12
    assert match.client_function == "loadItems"
    assert match.http_method == "GET"
    assert match.original_client_url == '"/api/items?active=true"'
    assert match.client_url == "/api/items?active=true"
    assert match.normalized_client_path == "/api/items"
    assert match.backend_route_path == "/api/items"
    assert match.backend_handler == "list_items"
    assert match.backend_source_file == "backend/routes.py"
    assert match.backend_start_line == 25
    assert match.backend_end_line == 31
    assert match.match_status == "matched"
    assert "same repository graph" in match.match_reason


def test_dynamic_route_parameter_names_match_by_segment_structure():
    assert _route_paths_match(
        "/stock/{symbol}/prediction",
        "/stock/{ticker}/prediction",
    )
    assert not _route_paths_match("/stock/{symbol}/prediction", "/stock/prediction")


def test_concrete_client_segment_matches_backend_parameter_route():
    repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id, url="/stock/RELIANCE/prediction"),
        _endpoint(path="/stock/{ticker}/prediction", handler="get_prediction"),
    )
    matches = match_client_requests_to_routes(flow, api)
    assert len(matches) == 1
    assert matches[0].normalized_client_path == "/stock/RELIANCE/prediction"


def test_different_methods_and_route_structures_do_not_match():
    repo_id = uuid.uuid4()
    request = _request(repo_id, method="POST")
    flow, api = _indexes(request, _endpoint(method="GET"))
    assert match_client_requests_to_routes(flow, api) == []

    flow, api = _indexes(request, _endpoint(method="POST", path="/api/other"))
    assert match_client_requests_to_routes(flow, api) == []


def test_unresolved_url_and_unknown_method_do_not_match():
    repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id, url=None, resolution_status="unresolved"),
        _endpoint(),
    )
    assert match_client_requests_to_routes(flow, api) == []

    flow, api = _indexes(
        _request(repo_id, method=None, method_resolution_status="unresolved"),
        _endpoint(),
    )
    assert match_client_requests_to_routes(flow, api) == []


def test_absolute_origin_is_not_assumed_to_be_the_backend():
    repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id, url="http://localhost:8000/api/items"),
        _endpoint(),
    )
    assert match_client_requests_to_routes(flow, api) == []


def test_stock_localhost_prediction_origin_remains_untrusted():
    repo_id = uuid.uuid4()
    request = _request(
        repo_id,
        url=None,
        raw_url="`http://localhost:8000/stock/${quote.symbol}/prediction`",
        resolution_status="unresolved",
    )
    request = ClientRequestEvidence(
        **{
            **request.__dict__,
            "path_template": "/stock/{dynamic}/prediction",
            "path_template_resolution_status": "resolved",
            "dynamic_path_segments": (1,),
            "origin": "http://localhost:8000",
        }
    )
    flow, api = _indexes(
        request, _endpoint(path="/stock/{ticker}/prediction", handler="predict")
    )
    assert match_client_requests_to_routes(flow, api) == []

    # Clearing the extracted origin metadata cannot make the absolute raw URL
    # appear root-relative to the matcher.
    forged_without_origin = replace(request, origin=None)
    flow, api = _indexes(
        forged_without_origin,
        _endpoint(path="/stock/{ticker}/prediction", handler="predict"),
    )
    assert match_client_requests_to_routes(flow, api) == []


@pytest.mark.parametrize(
    "mapping",
    [
        SimpleNamespace(
            repository_id="repo",
            graph_id="graph",
            origin="http://localhost:8000",
            source_file=".env.example",
            line_number=4,
            evidence="anything non-empty",
        ),
        SimpleNamespace(
            repository_id="repo",
            graph_id="graph",
            origin="http://localhost:8000",
            source_file=".env.example",
            line_number=4,
            evidence="anything non-empty",
            trust_state="verified",
            verification_proof=None,
        ),
        SimpleNamespace(
            repository_id="repo",
            graph_id="graph",
            origin="http://localhost:8000",
            evidence="free-form claim without source provenance",
            trust_state="verified",
            verification_proof=None,
        ),
        SimpleNamespace(
            repository_id="foreign-repo",
            graph_id="graph",
            origin="http://localhost:8000",
            source_file="missing.py",
            line_number=-1,
            evidence="stale evidence",
            trust_state="verified",
            verification_proof="caller-set proof",
        ),
        SimpleNamespace(
            repository_id="repo",
            graph_id="foreign-graph",
            origin="http://localhost:8000",
            source_file="missing.py",
            line_number=0,
            evidence="foreign graph evidence",
            trust_state="verified",
            verification_proof=object(),
        ),
    ],
)
def test_caller_created_mapping_or_claimed_verification_cannot_authorize_match(mapping):
    repo_id = uuid.uuid4()
    request = ClientRequestEvidence(
        **{
            **_request(
                repo_id,
                url=None,
                raw_url="`http://localhost:8000/stock/${quote.symbol}/prediction`",
                resolution_status="unresolved",
            ).__dict__,
            "path_template": "/stock/{dynamic}/prediction",
            "path_template_resolution_status": "resolved",
            "dynamic_path_segments": (1,),
            "origin": "http://localhost:8000",
        }
    )
    flow, api = _indexes(
        request, _endpoint(path="/stock/{ticker}/prediction", handler="predict")
    )

    # The matcher exposes no mapping injection point until an internal evidence
    # verifier exists; callers cannot promote metadata by setting a trust flag.
    assert "trusted_origin_mappings" not in inspect.signature(
        match_client_requests_to_routes
    ).parameters
    with pytest.raises(TypeError):
        match_client_requests_to_routes(
            flow, api, trusted_origin_mappings=(mapping,)
        )
    assert match_client_requests_to_routes(flow, api) == []


def test_match_response_schema_does_not_expose_evidence_or_verification_proof():
    fields = ClientBackendRouteMatchSchema.model_fields
    assert "evidence" not in fields
    assert "verification_proof" not in fields


def test_unresolved_effective_backend_route_never_matches():
    repo_id = uuid.uuid4()
    endpoint = _endpoint(path="/api/items")
    endpoint = DiscoveredEndpoint(
        **{**endpoint.__dict__, "effective_route_status": "unresolved"}
    )
    flow, api = _indexes(_request(repo_id), endpoint)
    assert match_client_requests_to_routes(flow, api) == []


def test_foreign_repository_and_graph_indexes_or_records_never_match():
    repo_id = uuid.uuid4()
    foreign_repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id),
        _endpoint(),
        api_repository_id=foreign_repo_id,
    )
    assert match_client_requests_to_routes(flow, api) == []

    flow, api = _indexes(
        _request(repo_id),
        _endpoint(),
        api_graph_id=uuid.uuid4(),
    )
    assert match_client_requests_to_routes(flow, api) == []

    foreign_request = _request(foreign_repo_id)
    flow, api = _indexes(foreign_request, _endpoint(), repository_id=repo_id)
    assert match_client_requests_to_routes(flow, api) == []


def test_ambiguous_duplicate_routes_do_not_create_a_relationship():
    repo_id = uuid.uuid4()
    flow, api = _indexes(
        _request(repo_id),
        _endpoint(),
        extra_endpoints=[_endpoint(endpoint_id="endpoint-2", handler="other_handler")],
    )
    assert match_client_requests_to_routes(flow, api) == []
