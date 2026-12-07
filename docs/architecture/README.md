# Git-Analyzer Architecture Intelligence Documentation

Welcome to the comprehensive architecture intelligence documentation suite for Git-Analyzer. This directory contains detailed specifications, API references, security guides, and developer walkthroughs for the architecture analysis engine implemented across Phase 4 (Stages 4.2 – 4.10).

---

## Documentation Index

### 1. [System Architecture & Subsystem Specification](ARCHITECTURE_INTELLIGENCE.md)
The complete technical specification of the Git-Analyzer Architecture Intelligence engine:
- High-level component architecture and pipeline topology.
- Staged graph promotion lifecycle, atomic SQLite/PostgreSQL transactions, and LRU cache invalidation.
- Module & Dependency Graph analysis (AST & Lexical import extraction, manifest path resolution, Tarjan SCC cycle detection).
- Declaration Mapping (functions, classes, methods, parameters, types, hierarchy trees).
- Multi-framework API Discovery (FastAPI, Flask, Django REST Framework, Express.js, Next.js).
- Database Schema Analysis (SQLAlchemy, Django ORM, Prisma, TypeORM, Drizzle ORM, Sequelize, Raw SQL DDL, migration tracking).
- Authentication & Authorization Flow Analysis (providers, route protection classification, RBAC mapping, secret redaction).
- Data Flow & Execution Flow Analysis (entry points, call graphs, sources, sinks, sensitive data flows, security diagnostics).
- Cross-File Impact & Blast Radius Analysis (multi-hop traversal, risk scoring, confidence evaluation).

### 2. [REST API Reference](REST_API_REFERENCE.md)
Exhaustive developer reference covering all 40 endpoints (1 analysis trigger + 39 analytical query endpoints):
- HTTP methods, exact routes, purpose, and two-tier authentication requirements.
- Path and query parameters with default values and validation bounds.
- Pydantic response models and representative realistic JSON response payloads.
- Pagination controls (`limit`, `offset`, `is_truncated`) and error response schemas (400, 401, 403, 404, 500).

### 3. [Security Model & Performance Architecture](SECURITY_AND_PERFORMANCE.md)
In-depth security analysis and performance guarantees:
- Threat model for analyzing untrusted third-party repositories.
- Two-tier HMAC service secret and signed user identity assertion protocol.
- Repository ownership isolation and path traversal prevention.
- Static isolation guarantee: untrusted repository code is strictly analyzed statically and never executed.
- Automatic secret detection and evidence snippet redaction (`[REDACTED_SECRET]`).
- In-memory bounded LRU caching architecture (16 entries per subsystem, ~105MB total budget).
- Algorithmic complexities and benchmarks ($O((V+E)\log V)$ Tarjan, $O(V+E)$ BFS).

### 4. [Developer Guide & Practical Walkthroughs](DEVELOPER_GUIDE.md)
Hands-on guides for developers, platform integrators, and maintainers:
- Local setup, environment configuration, and test assertion token generation.
- Triggering architecture analysis using PowerShell, curl, and Python.
- Querying dependency graphs, paths, and cycles.
- Exploring declarations, APIs, database schemas, and auth postures.
- Tracing data flows and computing cross-file impact blast radii.
- Running unit tests (`pytest`), linters (`ruff`), and frontend TypeScript checks (`tsc`).
- Troubleshooting common development and deployment issues.

---

## Related Root Documentation
- [`PROJECT_ARCHITECTURE.md`](file:///D:/git-project-finalyear/git-analyzer/PROJECT_ARCHITECTURE.md): Full project architecture including RAG, Vector Search, and Auth.
- [`FEATURE_STATUS.md`](file:///D:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md): Current status of all features across Phases 1–4.
- [`IMPROVEMENT_ROADMAP.md`](file:///D:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md): Phase 1 through Phase 4 improvement roadmap.
