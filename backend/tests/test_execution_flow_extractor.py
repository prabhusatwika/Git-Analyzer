from __future__ import annotations

from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.declaration_extractor import (
    DeclarationExtractor,
    ExtractedDeclaration,
)
from app.services.architecture.execution_flow_extractor import (
    ClientRequestExtractor,
    ExecutionFlowExtractor,
    JsTsExecutionFlowExtractor,
    PythonExecutionFlowExtractor,
    sanitize_evidence_secrets,
)
from app.services.architecture.execution_flow_service import ExecutionFlowService


def test_python_entry_points_extraction():
    extractor = PythonExecutionFlowExtractor()
    code = """
import click

if __name__ == "__main__":
    print("Running directly")

@click.command()
def cli_tool():
    pass

@celery.task
def process_data(task_id: int):
    pass

@app.on_event("startup")
def startup_event():
    pass

@scheduler.scheduled_job("cron", hour=2)
def nightly_cleanup():
    pass
"""
    eps, calls, srcs, snks, diags = extractor.extract("app/cli_and_jobs.py", code)

    types = {ep.entry_type for ep in eps}
    assert "cli" in types
    assert "background_job" in types
    assert "event_handler" in types
    assert "scheduled_task" in types

    names = {ep.name for ep in eps}
    assert "__main__" in names
    assert "cli_tool" in names
    assert "process_data" in names
    assert "startup_event" in names
    assert "nightly_cleanup" in names


def test_python_call_graph_and_dynamic_dispatch():
    extractor = PythonExecutionFlowExtractor()
    code = """
import os
import json

def process_order(order_id: int):
    data = fetch_order(order_id)
    dispatch_fn = getattr(handlers, "handle_item")
    result = dispatch_fn(data)
    os.system("echo processed")
    return result

def fetch_order(order_id: int):
    return {"id": order_id}
"""
    eps, calls, srcs, snks, diags = extractor.extract("app/orders.py", code)

    callee_names = {c.callee_name for c in calls}
    assert "fetch_order" in callee_names
    assert "getattr" in callee_names
    assert "os.system" in callee_names

    # Verify dynamic call diagnostic
    dyn_diags = [d for d in diags if d.category == "unresolved_dynamic_dispatch"]
    assert len(dyn_diags) >= 1
    assert "getattr" in dyn_diags[0].message


def test_python_sources_and_sinks_extraction():
    extractor = PythonExecutionFlowExtractor()
    code = """
import os
import subprocess
import logging

logger = logging.getLogger(__name__)

def handle_request():
    api_key = os.environ.get("API_KEY")
    content = Path.read_text("data.txt")
    db_items = session.query(Item).filter_by(active=True).all()

    session.add(NewItem())
    session.commit()
    logger.info("Processed item")
    subprocess.run("rm -rf /tmp/scratch", shell=True)
"""
    eps, calls, srcs, snks, diags = extractor.extract("app/services.py", code)

    src_types = {s.source_type for s in srcs}
    assert "env_var" in src_types
    assert "file_read" in src_types
    assert "database_read" in src_types

    snk_types = {sk.sink_type for sk in snks}
    assert "db_write" in snk_types
    assert "logging" in snk_types
    assert "command_exec" in snk_types

    # Command injection risk detection
    cmd_diags = [d for d in diags if d.category == "command_injection_risk"]
    assert len(cmd_diags) >= 1
    assert cmd_diags[0].severity == "critical"


def test_jsts_execution_flow_extraction():
    extractor = JsTsExecutionFlowExtractor()
    code = """#!/usr/bin/env node
import { exec } from "child_process";
import cron from "node-cron";

process.on("SIGINT", () => {
    console.log("Shutting down");
});

cron.schedule("0 0 * * *", () => {
    const token = process.env.AUTH_TOKEN;
    exec("deploy.sh");
});

export async function handler(req, res) {
    const user = req.body.user;
    await prisma.user.create({ data: { user } });
    return res.json({ success: true });
}
"""
    eps, calls, srcs, snks, diags = extractor.extract("src/server.ts", code)

    ep_types = {ep.entry_type for ep in eps}
    assert "cli" in ep_types
    assert "event_handler" in ep_types
    assert "scheduled_task" in ep_types

    src_types = {s.source_type for s in srcs}
    assert "env_var" in src_types
    assert "http_param" in src_types

    snk_types = {sk.sink_type for sk in snks}
    assert "command_exec" in snk_types
    assert "logging" in snk_types
    assert "db_write" in snk_types
    assert "http_response" in snk_types

    diags_cats = {d.category for d in diags}
    assert "command_injection_risk" in diags_cats


def test_client_request_fetch_literal_preserves_source_and_function_provenance():
    source = 'function loadStocks() {\n  return fetch("/api/stocks");\n}'
    path = "src/lib/stocks.ts"
    declarations = DeclarationExtractor().extract(source, path).declarations

    requests = ClientRequestExtractor().extract(
        source, path, "repo-owner/repo-name", declarations
    )

    assert len(requests) == 1
    request = requests[0]
    assert request.repository_id == "repo-owner/repo-name"
    assert request.source_file == path
    assert request.line_number == 2
    assert request.enclosing_function == "loadStocks"
    assert request.client == "fetch"
    assert request.http_method == "GET"
    assert request.method_resolution_status == "resolved_default"
    assert request.raw_url_expression == '"/api/stocks"'
    assert request.resolved_url == "/api/stocks"
    assert request.resolution_status == "resolved"


def test_client_request_fetch_explicit_method_and_default_method():
    source = """
async function updateStocks(url: string) {
  await fetch(url, { method: "POST", headers: { "x-mode": "safe" } });
  await fetch("/api/stocks");
}
"""
    path = "src/lib/stocks.ts"
    declarations = DeclarationExtractor().extract(source, path).declarations

    requests = ClientRequestExtractor().extract(source, path, "repo-uuid-1", declarations)

    assert [request.http_method for request in requests] == ["POST", "GET"]
    assert requests[0].raw_url_expression == "url"
    assert requests[0].resolved_url is None
    assert requests[0].resolution_status == "unresolved"
    assert requests[0].method_resolution_status == "resolved"
    assert requests[0].enclosing_function == "updateStocks"
    assert requests[1].method_resolution_status == "resolved_default"


def test_client_request_axios_method_helpers_and_config_object():
    source = """
function loadAndCreate() {
  axios.get("/api/stocks");
  axios.post("/api/stocks", payload);
  axios({ method: "GET", url: "/api/profile" });
  axios.request({ method: "GET", url: "/api/profile" });
}
"""
    path = "src/api/client.ts"
    declarations = DeclarationExtractor().extract(source, path).declarations

    requests = ClientRequestExtractor().extract(source, path, "repo-uuid-2", declarations)

    assert [(request.client, request.http_method) for request in requests] == [
        ("axios", "GET"),
        ("axios", "POST"),
        ("axios", "GET"),
        ("axios", "GET"),
    ]
    assert [request.resolved_url for request in requests] == [
        "/api/stocks",
        "/api/stocks",
        "/api/profile",
        "/api/profile",
    ]
    assert all(request.enclosing_function == "loadAndCreate" for request in requests)


def test_client_request_dynamic_urls_and_methods_remain_unresolved():
    source = """
function requestData(url: string, method: string) {
  fetch(`/api/${url}`, { method });
  fetch(url, options);
  axios({ url: buildUrl(url), method });
  fetch("/api/stocks", { method: "PURGE" });
  fetch("/api/stocks", { method: "POST", ...options });
}
"""
    path = "src/api/dynamic.ts"
    declarations = DeclarationExtractor().extract(source, path).declarations

    requests = ClientRequestExtractor().extract(source, path, "repo-uuid-3", declarations)

    assert len(requests) == 5
    assert all(request.resolution_status == "unresolved" for request in requests[:3])
    assert all(request.resolved_url is None for request in requests[:3])
    assert requests[0].http_method is None
    assert requests[0].method_resolution_status == "unresolved"
    assert requests[1].http_method is None
    assert requests[1].method_resolution_status == "unresolved"
    assert requests[2].raw_url_expression == "buildUrl(url)"
    assert requests[2].http_method is None
    assert requests[2].method_resolution_status == "unresolved"
    assert requests[3].resolved_url == "/api/stocks"
    assert requests[3].http_method is None
    assert requests[3].method_resolution_status == "unresolved"
    assert requests[4].http_method is None
    assert requests[4].method_resolution_status == "unresolved"


def test_instrument_hero_prediction_call_is_captured_as_dynamic_fetch():
    source = """export function InstrumentHero({ quote }) {
  useEffect(() => {
    fetch(`http://localhost:8000/stock/${quote.symbol}/prediction`)
      .then((response) => response.json());
  }, [quote.symbol]);
}
"""
    path = "src/components/dashboard/instrument-hero.tsx"
    declarations = DeclarationExtractor().extract(source, path).declarations

    requests = ClientRequestExtractor().extract(source, path, "repo-uuid-4", declarations)

    assert len(requests) == 1
    assert requests[0].line_number == 3
    assert requests[0].enclosing_function == "InstrumentHero"
    assert requests[0].http_method == "GET"
    assert requests[0].raw_url_expression.startswith("`http://localhost:8000/")
    assert requests[0].resolved_url is None
    assert requests[0].resolution_status == "unresolved"
    assert requests[0].path_template == "/stock/{dynamic}/prediction"
    assert requests[0].path_template_resolution_status == "resolved"
    assert requests[0].dynamic_path_segments == (1,)
    assert requests[0].origin == "http://localhost:8000"


def test_client_request_collection_is_repository_scoped_in_execution_index():
    import uuid

    repository_id = uuid.uuid4()
    service = ExecutionFlowService()
    index = service.build_index_from_files(
        repository_id=repository_id,
        graph_id=uuid.uuid4(),
        files_dict={"src/api/client.ts": 'export function load() { return fetch("/api/items"); }'},
    )

    requests, total, truncated = index.list_client_requests()
    assert total == 1
    assert not truncated
    assert requests[0].repository_id == str(repository_id)
    assert requests[0].source_file == "src/api/client.ts"


def test_sensitive_data_flow_correlation_and_redaction():
    extractor = ExecutionFlowExtractor()
    files = {
        "app/auth_controller.py": """
import os
import logging

logger = logging.getLogger(__name__)

def login():
    user_password = os.environ.get("DB_PASSWORD")
    logger.info(f"Connecting with password: {user_password}")
"""
    }

    eps, calls, srcs, snks, flows, diags = extractor.extract(files=files)

    sensitive_flows = [f for f in flows if f.is_sensitive]
    assert len(sensitive_flows) >= 1
    assert sensitive_flows[0].risk_level == "high"
    assert sensitive_flows[0].sensitivity_category == "credential"

    # Verify secret evidence sanitization
    raw_ev = "API_KEY='super_secret_123456789'"
    sanitized = sanitize_evidence_secrets(raw_ev)
    assert "super_secret_123456789" not in sanitized
    assert "***REDACTED***" in sanitized


def test_coordinator_correlates_declarations_and_endpoints():
    extractor = ExecutionFlowExtractor()
    endpoint = DiscoveredEndpoint(
        endpoint_id="ep-101",
        http_method="POST",
        route_path="/api/orders",
        handler_name="create_order",
        handler_declaration_id="decl-order-1",
        file_path="app/api.py",
        start_line=10,
        end_line=25,
        framework="FastAPI",
    )
    declaration = ExtractedDeclaration(
        declaration_id="decl-sub-1",
        name="calculate_tax",
        qualified_name="app.pricing.calculate_tax",
        declaration_type="function",
        file_path="app/pricing.py",
        start_line=1,
        end_line=15,
        parameters=(),
    )
    files = {
        "app/api.py": """
def create_order(payload: dict):
    tax = calculate_tax(payload)
    return {"tax": tax}
"""
    }

    eps, calls, srcs, snks, flows, diags = extractor.extract(
        files=files,
        endpoints=[endpoint],
        declarations=[declaration],
    )

    api_eps = [ep for ep in eps if ep.entry_type == "api_route"]
    assert len(api_eps) == 1
    assert api_eps[0].name == "POST /api/orders"
    assert api_eps[0].handler_declaration_id == "decl-order-1"


def test_adversarial_and_empty_syntax_handling():
    extractor = ExecutionFlowExtractor()
    files = {
        "corrupt.py": "def broken(syntax: ;;; (((",
        "empty.ts": "",
        "comments_only.py": "# Just a comment\n# Another comment\n",
    }

    # Must execute safely without unhandled exception
    eps, calls, srcs, snks, flows, diags = extractor.extract(files=files)
    assert isinstance(eps, list)
    assert isinstance(calls, list)
    assert isinstance(srcs, list)
    assert isinstance(snks, list)
    assert isinstance(flows, list)
    assert isinstance(diags, list)
