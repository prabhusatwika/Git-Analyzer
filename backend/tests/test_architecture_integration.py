import uuid

from app.services.architecture.graph_service import ArchitectureGraphService


def test_python_layered_repository_integration():
    """Tests end-to-end extraction and resolution on a layered Python project."""
    service = ArchitectureGraphService()
    repo_id = uuid.uuid4()

    files = {
        "backend/requirements.txt": (
            "fastapi==0.110.0\nsqlalchemy==2.0.25\npydantic-settings==2.2.0\n"
        ),
        "backend/app/main.py": (
            "import os\n"
            "from fastapi import FastAPI\n"
            "from app.api.v1.endpoints import api_router\n"
            "from app.core.config import settings\n"
            "\n"
            "app = FastAPI(title=settings.APP_NAME)\n"
            "app.include_router(api_router)\n"
        ),
        "backend/app/api/v1/endpoints.py": (
            "from fastapi import APIRouter\n"
            "from app.services.user_service import UserService\n"
            "\n"
            "api_router = APIRouter()\n"
        ),
        "backend/app/services/user_service.py": (
            "from app.models.user import User\n"
            "from app.core.config import settings\n"
            "\n"
            "class UserService:\n"
            "    pass\n"
        ),
        "backend/app/models/user.py": (
            "from sqlalchemy.orm import DeclarativeBase\n\nclass User:\n    id: int\n"
        ),
        "backend/app/core/config.py": (
            "import os\n"
            "from pydantic_settings import BaseSettings\n"
            "\n"
            "class Settings(BaseSettings):\n"
            "    APP_NAME: str = 'TestApp'\n"
            "\n"
            "settings = Settings()\n"
        ),
    }

    graph = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo_id,
        commit_hash="py-commit-01",
    )

    assert graph.total_nodes > 0
    assert graph.total_edges > 0

    node_map = {n.file_path: n for n in graph.nodes}
    assert "backend/app/main.py" in node_map
    assert "backend/app/api/v1/endpoints.py" in node_map
    assert "backend/app/services/user_service.py" in node_map
    assert "backend/app/models/user.py" in node_map
    assert "backend/app/core/config.py" in node_map

    # Check layer classification
    assert node_map["backend/app/api/v1/endpoints.py"].layer == "api"
    assert node_map["backend/app/services/user_service.py"].layer == "service"
    assert node_map["backend/app/models/user.py"].layer == "model"
    assert node_map["backend/app/core/config.py"].layer == "config"

    # Check edges and resolutions
    edges = graph.edges
    internal_edges = [e for e in edges if e.resolution_status == "RESOLVED_INTERNAL"]
    third_party_edges = [e for e in edges if e.resolution_status == "RESOLVED_THIRD_PARTY"]

    # Endpoints -> UserService
    user_service_edges = [
        e for e in internal_edges if e.source_file == "backend/app/api/v1/endpoints.py"
    ]
    assert len(user_service_edges) == 1
    assert user_service_edges[0].resolved_target_file == "backend/app/services/user_service.py"
    assert user_service_edges[0].symbol_name == "UserService"

    # Main -> Endpoints
    main_endpoints_edges = [
        e
        for e in internal_edges
        if e.source_file == "backend/app/main.py" and "endpoints" in e.target_raw
    ]
    assert len(main_endpoints_edges) == 1
    assert main_endpoints_edges[0].resolved_target_file == "backend/app/api/v1/endpoints.py"

    # Fastapi -> Manifest third party
    fastapi_edges = [e for e in third_party_edges if e.target_raw == "fastapi"]
    assert len(fastapi_edges) >= 1

    # Evidence verified
    for edge in edges:
        assert len(edge.evidence) == 1
        ev = edge.evidence[0]
        assert ev.confidence == "VERIFIED"
        assert ev.start_line >= 1
        assert ev.end_line >= ev.start_line
        assert len(ev.raw_snippet) > 0


def test_nextjs_typescript_repository_integration():
    """Tests end-to-end extraction and resolution on a Next.js TypeScript project."""
    service = ArchitectureGraphService()
    repo_id = uuid.uuid4()

    files = {
        "tsconfig.json": """{
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {
                    "@/*": ["./*"]
                }
            }
        }""",
        "package.json": """{
            "name": "next-app",
            "dependencies": {
                "next": "^14.1.0",
                "react": "^18.2.0",
                "axios": "^1.6.0",
                "clsx": "^2.1.0"
            }
        }""",
        "app/page.tsx": (
            "import React from 'react';\n"
            "import { Dashboard } from '@/components/Dashboard';\n"
            "import { apiClient } from '@/lib/api-client';\n"
            "\n"
            "export default function Page() { return <Dashboard />; }\n"
        ),
        "components/Dashboard.tsx": (
            "import React from 'react';\n"
            "import { cn } from '@/lib/utils';\n"
            "import type { UserProfile } from '@/types/user';\n"
            "\n"
            "export function Dashboard() { return <div>Dashboard</div>; }\n"
        ),
        "lib/api-client.ts": (
            "import axios from 'axios';\n\nexport const apiClient = axios.create();\n"
        ),
        "lib/utils.ts": (
            "import { clsx } from 'clsx';\n"
            "\n"
            "export function cn(...inputs: any[]) { return clsx(inputs); }\n"
        ),
        "types/user.ts": (
            "export interface UserProfile {\n    id: string;\n    name: string;\n}\n"
        ),
    }

    graph = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo_id,
        commit_hash="ts-commit-01",
    )

    assert graph.total_nodes > 0
    assert graph.total_edges > 0

    node_map = {n.file_path: n for n in graph.nodes}
    assert "app/page.tsx" in node_map
    assert "components/Dashboard.tsx" in node_map
    assert "lib/api-client.ts" in node_map
    assert "lib/utils.ts" in node_map
    assert "types/user.ts" in node_map

    # Check layer classification
    assert node_map["app/page.tsx"].layer == "ui"
    assert node_map["components/Dashboard.tsx"].layer == "ui"
    assert node_map["lib/api-client.ts"].layer == "util"
    assert node_map["lib/utils.ts"].layer == "util"

    # Check path alias @/* resolution to internal files
    dashboard_edge = next(
        e
        for e in graph.edges
        if e.source_file == "app/page.tsx" and "@" in e.target_raw and "Dashboard" in e.target_raw
    )
    assert dashboard_edge.resolution_status == "RESOLVED_INTERNAL"
    assert dashboard_edge.resolved_target_file == "components/Dashboard.tsx"

    # Check type-only import in Dashboard.tsx
    type_edge = next(
        e
        for e in graph.edges
        if e.source_file == "components/Dashboard.tsx" and "user" in e.target_raw
    )
    assert type_edge.resolution_status == "RESOLVED_INTERNAL"
    assert type_edge.resolved_target_file == "types/user.ts"
    assert type_edge.is_type_only is True

    # Check third party package resolution
    axios_edge = next(
        e for e in graph.edges if e.source_file == "lib/api-client.ts" and e.target_raw == "axios"
    )
    assert axios_edge.resolution_status == "RESOLVED_THIRD_PARTY"
