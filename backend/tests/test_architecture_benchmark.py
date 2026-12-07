import time
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.architecture.graph_service import ArchitectureGraphService

sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
BenchSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_bench_db():
    Base.metadata.create_all(bind=sqlite_engine)
    yield
    Base.metadata.drop_all(bind=sqlite_engine)


def _generate_synthetic_repo(num_files: int) -> dict[str, str]:
    """Generates a synthetic multi-language repository with manifests and cross-file imports."""
    files: dict[str, str] = {
        "requirements.txt": (
            "fastapi==0.110.0\npydantic==2.6.4\nsqlalchemy==2.0.28\nrequests==2.31.0\n"
        ),
        "package.json": """{
            "name": "benchmark-app",
            "dependencies": {
                "react": "^18.2.0",
                "next": "^14.1.0",
                "lodash": "^4.17.21"
            }
        }""",
        "tsconfig.json": """{
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {
                    "@/*": ["./*"]
                }
            }
        }""",
    }

    half = (num_files - 3) // 2

    # Generate Python files
    for i in range(half):
        import_stmt = (
            f"from app.services.svc_{max(0, i - 1)} import Service{max(0, i - 1)}\n"
            if i > 0
            else "from app.models.user import User\n"
        )
        content = (
            f"import os\n"
            f"import sys\n"
            f"from fastapi import FastAPI\n"
            f"{import_stmt}"
            f"class Service{i}:\n"
            f"    def do_work_{i}(self):\n"
            f"        return {i}\n"
        )
        files[f"app/services/svc_{i}.py"] = content

    files["app/models/user.py"] = "from sqlalchemy import String\nclass User:\n    id: int = 1\n"

    # Generate JS/TS files
    remaining = (num_files - 3) - half - 1
    for j in range(remaining):
        target_cmp = f"components/Comp{max(0, j - 1)}" if j > 0 else "components/Comp0"
        import_stmt = (
            f"import {{ Comp{max(0, j - 1)} }} from '@/{target_cmp}';\n"
            if j > 0
            else "import React from 'react';\n"
        )
        content = (
            f"import React from 'react';\n"
            f"import _ from 'lodash';\n"
            f"{import_stmt}"
            f"export function Comp{j}() {{\n"
            f"    return <div>Component {j}</div>;\n"
            f"}}\n"
        )
        files[f"components/Comp{j}.tsx"] = content

    return files


def _run_measured_benchmark(file_count: int, db) -> dict[str, float]:
    files = _generate_synthetic_repo(file_count)
    service = ArchitectureGraphService()

    user = User(
        github_user_id=f"bench-user-{file_count}",
        github_username=f"bench_{file_count}",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    repo = ConnectedRepository(
        id=uuid.uuid4(),
        user_id=user.id,
        github_repo_id=20000 + file_count,
        name=f"bench-repo-{file_count}",
        full_name=f"bench/repo-{file_count}",
        default_branch="main",
        html_url=f"https://github.com/bench/repo-{file_count}",
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)

    t0 = time.perf_counter()

    # 1. Extraction & Resolution & Construction
    graph = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="bench-commit",
        db=None,
    )
    t1 = time.perf_counter()

    # 2. Persistence & Promotion
    service._atomically_persist_and_promote(db, graph, repo.id)
    t2 = time.perf_counter()

    total_time = t2 - t0
    build_time = t1 - t0
    persist_time = t2 - t1

    return {
        "file_count": len(files),
        "node_count": graph.total_nodes,
        "edge_count": graph.total_edges,
        "build_and_resolve_ms": build_time * 1000.0,
        "persist_ms": persist_time * 1000.0,
        "total_ms": total_time * 1000.0,
    }


def test_small_fixture_benchmark():
    """Benchmark on small repository fixture (~25 files)."""
    db = BenchSessionLocal()
    try:
        metrics = _run_measured_benchmark(25, db)
        print(f"\n[BENCHMARK] Small Fixture ({metrics['file_count']} files):")
        print(f"  Nodes: {metrics['node_count']}, Edges: {metrics['edge_count']}")
        print(f"  Build & Resolve: {metrics['build_and_resolve_ms']:.2f} ms")
        print(f"  DB Persistence:  {metrics['persist_ms']:.2f} ms")
        print(f"  Total Time:      {metrics['total_ms']:.2f} ms")

        assert metrics["file_count"] >= 20
        assert metrics["node_count"] > 0
        assert metrics["edge_count"] > 0
        assert metrics["total_ms"] < 2000.0  # Must complete well within 2 seconds
    finally:
        db.close()


def test_medium_fixture_benchmark():
    """Benchmark on medium repository fixture (~250 files)."""
    db = BenchSessionLocal()
    try:
        metrics = _run_measured_benchmark(250, db)
        print(f"\n[BENCHMARK] Medium Fixture ({metrics['file_count']} files):")
        print(f"  Nodes: {metrics['node_count']}, Edges: {metrics['edge_count']}")
        print(f"  Build & Resolve: {metrics['build_and_resolve_ms']:.2f} ms")
        print(f"  DB Persistence:  {metrics['persist_ms']:.2f} ms")
        print(f"  Total Time:      {metrics['total_ms']:.2f} ms")

        assert metrics["file_count"] >= 240
        assert metrics["node_count"] > 0
        assert metrics["edge_count"] > 0
        assert metrics["total_ms"] < 15000.0  # Must complete well within 15 seconds
    finally:
        db.close()
