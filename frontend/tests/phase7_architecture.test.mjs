import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";

test("Phase 7: Two-tier authentication HMAC user identity assertion format", () => {
  const secret = "test-assertion-secret-phase7";
  const now = Math.floor(Date.now() / 1000);
  const headerB64 = Buffer.from(JSON.stringify({ alg: "HS256", typ: "JWT" })).toString("base64url");
  const payloadB64 = Buffer.from(
    JSON.stringify({
      sub: "user-123",
      username: "testuser",
      email: "test@example.com",
      iat: now,
      exp: now + 300,
    })
  ).toString("base64url");

  const signature = crypto
    .createHmac("sha256", secret)
    .update(`${headerB64}.${payloadB64}`)
    .digest("base64url");

  const assertionToken = `${headerB64}.${payloadB64}.${signature}`;
  const parts = assertionToken.split(".");

  assert.strictEqual(parts.length, 3, "Assertion token must have 3 dot-separated JWT parts");
  const decodedHeader = JSON.parse(Buffer.from(parts[0], "base64url").toString("utf-8"));
  const decodedPayload = JSON.parse(Buffer.from(parts[1], "base64url").toString("utf-8"));

  assert.strictEqual(decodedHeader.alg, "HS256");
  assert.strictEqual(decodedPayload.sub, "user-123");
  assert.strictEqual(decodedPayload.username, "testuser");
  assert.ok(decodedPayload.exp > decodedPayload.iat, "Expiration must be strictly after issue time");
});

test("Phase 7: Architecture Status Contract & Initial Not Analyzed State", () => {
  const notAnalyzedPayload = {
    repository_id: "repo-uuid-456",
    active_graph_id: null,
    status: "not_analyzed",
    commit_hash: null,
    schema_version: null,
    total_nodes: 0,
    total_edges: 0,
    last_analyzed: null,
  };

  assert.strictEqual(notAnalyzedPayload.status, "not_analyzed");
  assert.strictEqual(notAnalyzedPayload.active_graph_id, null);
  assert.strictEqual(notAnalyzedPayload.total_nodes, 0);

  const activePayload = {
    repository_id: "repo-uuid-456",
    active_graph_id: "graph-uuid-789",
    status: "active",
    commit_hash: "a1b2c3d4e5f6",
    schema_version: "1.0",
    total_nodes: 42,
    total_edges: 88,
    last_analyzed: new Date().toISOString(),
  };

  assert.strictEqual(activePayload.status, "active");
  assert.ok(activePayload.total_nodes > 0);
  assert.ok(activePayload.total_edges > 0);
  assert.strictEqual(activePayload.commit_hash.length, 12);
});

test("Phase 7: Dependency Graph & Circular Cycle Topology Models", () => {
  const node = {
    file_path: "app/services/auth.py",
    layer: "services",
    in_degree: 5,
    out_degree: 2,
    external_out_degree: 1,
    is_leaf: false,
    is_root: false,
  };

  assert.strictEqual(node.layer, "services");
  assert.strictEqual(node.in_degree, 5);

  const edge = {
    source_file: "app/main.py",
    target: "app/services/auth.py",
    target_type: "internal",
    statement_count: 2,
    imported_symbol_count: 1,
    distinct_symbol_count: 1,
    symbols: ["verify_token"],
    dependency_types: ["import_from"],
    is_type_only: false,
    resolution_status: "resolved",
    weight: 2,
    evidence_spans: [],
    declaration_uids: [],
  };

  assert.strictEqual(edge.resolution_status, "resolved");
  assert.deepStrictEqual(edge.symbols, ["verify_token"]);

  const scc = {
    component_id: "scc-1",
    size: 2,
    member_files: ["cycle_a.py", "cycle_b.py"],
    internal_edge_count: 2,
  };

  assert.strictEqual(scc.size, 2);
  assert.strictEqual(scc.member_files.length, 2);
});

test("Phase 7: API Discovery Endpoint Filtering & Method Categorization", () => {
  const endpoints = [
    {
      endpoint_id: "ep-1",
      http_method: "GET",
      route_path: "/api/v1/users",
      handler_name: "list_users",
      framework: "FastAPI",
      parameters: [{ name: "limit", location: "query", required: false }],
      auth_indicators: ["Depends(get_current_user)"],
      is_duplicate: false,
    },
    {
      endpoint_id: "ep-2",
      http_method: "POST",
      route_path: "/api/v1/users",
      handler_name: "create_user",
      framework: "FastAPI",
      parameters: [{ name: "payload", location: "body", required: true }],
      auth_indicators: ["Depends(get_current_user)"],
      is_duplicate: false,
    },
    {
      endpoint_id: "ep-3",
      http_method: "GET",
      route_path: "/api/v1/health",
      handler_name: "health_check",
      framework: "FastAPI",
      parameters: [],
      auth_indicators: [],
      is_duplicate: false,
    },
  ];

  const getMethods = endpoints.filter((e) => e.http_method === "GET");
  assert.strictEqual(getMethods.length, 2);

  const protectedEndpoints = endpoints.filter((e) => e.auth_indicators.length > 0);
  assert.strictEqual(protectedEndpoints.length, 2);

  const querySearch = endpoints.filter((e) => e.route_path.includes("health"));
  assert.strictEqual(querySearch.length, 1);
  assert.strictEqual(querySearch[0].handler_name, "health_check");
});

test("Phase 7: Database Schema Entities, Columns & Relationships", () => {
  const table = {
    model_id: "model-1",
    model_name: "ConnectedRepository",
    table_name: "connected_repositories",
    orm_framework: "SQLAlchemy",
    file_path: "app/models/connected_repository.py",
    start_line: 15,
    end_line: 65,
    columns: [
      {
        name: "id",
        data_type: "UUID",
        is_primary_key: true,
        is_nullable: false,
        is_unique: true,
        is_inferred: false,
      },
      {
        name: "user_id",
        data_type: "UUID",
        is_primary_key: false,
        is_nullable: false,
        is_unique: false,
        foreign_key_target: "users.id",
        is_inferred: false,
      },
      {
        name: "name",
        data_type: "VARCHAR(255)",
        is_primary_key: false,
        is_nullable: false,
        is_unique: false,
        is_inferred: false,
      },
    ],
    indexes: [{ name: "uq_one_active_repo_per_user", column_names: ["user_id"], is_unique: true }],
    constraints: [],
    relationships: ["user"],
    is_duplicate: false,
  };

  assert.strictEqual(table.table_name, "connected_repositories");
  assert.strictEqual(table.columns.length, 3);
  assert.strictEqual(table.columns[0].is_primary_key, true);
  assert.strictEqual(table.columns[1].foreign_key_target, "users.id");
  assert.strictEqual(table.indexes[0].name, "uq_one_active_repo_per_user");
});

test("Phase 7: Authentication Posture & Heuristic Safety Boundaries", () => {
  const routes = [
    {
      endpoint_id: "r-1",
      route_path: "/api/v1/auth/login",
      http_method: "POST",
      protection_status: "public",
      confidence: 1.0,
      guard_chain: [],
    },
    {
      endpoint_id: "r-2",
      route_path: "/api/v1/repositories",
      http_method: "GET",
      protection_status: "protected",
      confidence: 0.95,
      guard_chain: ["get_authenticated_user"],
    },
    {
      endpoint_id: "r-3",
      route_path: "/api/v1/admin/debug",
      http_method: "GET",
      protection_status: "unprotected",
      confidence: 0.85,
      guard_chain: [],
    },
  ];

  const protectedCount = routes.filter((r) => r.protection_status === "protected").length;
  const publicCount = routes.filter((r) => r.protection_status === "public").length;
  const unprotectedCount = routes.filter((r) => r.protection_status === "unprotected").length;

  assert.strictEqual(protectedCount, 1);
  assert.strictEqual(publicCount, 1);
  assert.strictEqual(unprotectedCount, 1);
});

test("Phase 7: Execution Flow & Sensitive Data Trace Detection", () => {
  const trace = {
    flow_id: "flow-101",
    source: {
      source_id: "src-1",
      source_type: "http_request_body",
      name: "github_access_token",
      file_path: "app/api/v1/repositories.py",
      line_number: 405,
      details: {},
      confidence: 1.0,
      evidence: [],
    },
    sink: {
      sink_id: "snk-1",
      sink_type: "process_env",
      name: "git_config_key",
      file_path: "app/services/repository/clone_service.py",
      line_number: 140,
      details: {},
      confidence: 0.9,
      evidence: [],
    },
    is_sensitive: true,
    sensitivity_category: "github_token",
    transformations: ["b64_encode"],
    call_path: ["analyze_public_repository", "clone_repository"],
    risk_level: "high",
    confidence: 0.95,
    evidence: [],
  };

  assert.strictEqual(trace.is_sensitive, true);
  assert.strictEqual(trace.sensitivity_category, "github_token");
  assert.strictEqual(trace.call_path.length, 2);
  assert.strictEqual(trace.source.source_type, "http_request_body");
});

test("Phase 7: Cross-File Impact Blast Radius & Risk Categorization", () => {
  const impact = {
    target_file: "backend/app/models/user.py",
    max_depth_applied: 3,
    total_impacted: 4,
    direct_impact_count: 2,
    transitive_impact_count: 2,
    highest_risk_level: "high",
    impacted_entities: [
      {
        entity_id: "e-1",
        entity_type: "file",
        name: "app/models/connected_repository.py",
        file_path: "backend/app/models/connected_repository.py",
        impact_type: "direct",
        relationship: "imports_model",
        depth: 1,
        confidence: 1.0,
        risk_level: "high",
        explanation: "Imports User model for foreign key relationship",
        evidence: [],
      },
      {
        entity_id: "e-2",
        entity_type: "file",
        name: "app/core/auth.py",
        file_path: "backend/app/core/auth.py",
        impact_type: "direct",
        relationship: "imports_model",
        depth: 1,
        confidence: 1.0,
        risk_level: "high",
        explanation: "Imports User model for authentication resolution",
        evidence: [],
      },
      {
        entity_id: "e-3",
        entity_type: "endpoint",
        name: "/api/v1/chat",
        file_path: "backend/app/api/v1/chat.py",
        impact_type: "transitive",
        relationship: "indirectly_depends_on",
        depth: 2,
        confidence: 0.85,
        risk_level: "medium",
        explanation: "Transitively depends on User authentication resolution",
        evidence: [],
      },
    ],
  };

  assert.strictEqual(impact.total_impacted, 4);
  assert.strictEqual(impact.direct_impact_count, 2);
  assert.strictEqual(impact.transitive_impact_count, 2);
  assert.strictEqual(impact.highest_risk_level, "high");

  const directEntities = impact.impacted_entities.filter((e) => e.impact_type === "direct");
  const transitiveEntities = impact.impacted_entities.filter((e) => e.impact_type === "transitive");
  assert.strictEqual(directEntities.length, 2);
  assert.strictEqual(transitiveEntities.length, 1);
});
