import json
from unittest.mock import MagicMock

import chromadb
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.auth import create_user_identity_assertion
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.schemas.github_repository import RepositoryResponse
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_multi_language_frameworks_databases_dependencies_and_evidence(tmp_path):
    repo = tmp_path / "fullstack-app"
    _write(
        repo / "README.md",
        """---
title: ignored
---
[![CI](https://example.com/ci.svg)](https://example.com)
<a href="https://example.com"><img src="badge.png"/></a>

# RepoMind Fullstack

AI-powered repository intelligence platform built for fast analysis.

```markdown
# Not A Real Heading
```

## Architecture
Runs FastAPI backend and Next.js frontend.

## Setup
Install dependencies.
""",
    )
    _write(
        repo / "backend" / "requirements.txt",
        """# Core deps
fastapi==0.115.0  # API
uvicorn[standard]>=0.30.0
sqlalchemy==2.0.35
alembic==1.13.3
psycopg2-binary==2.9.9
ollama==0.4.0
-r extra.txt
not a real dependency line
""",
    )
    _write(
        repo / "backend" / "pyproject.toml",
        """[project]
name = "backend"
dependencies = ["pydantic>=2.9.0"]

[project.optional-dependencies]
dev = ["pytest>=8.0.0"]
""",
    )
    _write(
        repo / "backend" / "alembic.ini",
        "[alembic]\nscript_location = migrations\n",
    )
    _write(
        repo / "backend" / "app" / "main.py",
        """from fastapi import FastAPI

app = FastAPI(title="Demo")
""",
    )
    _write(
        repo / "backend" / "db" / "schema.sql",
        "CREATE TABLE repositories (id INT PRIMARY KEY);\n",
    )
    _write(
        repo / "frontend" / "package.json",
        json.dumps(
            {
                "name": "frontend",
                "packageManager": "pnpm@9.5.0",
                "main": "src/app/page.tsx",
                "dependencies": {
                    "next": "15.1.0",
                    "react": "19.0.0",
                    "next-auth": "5.0.0",
                    "@prisma/client": "5.20.0",
                },
                "devDependencies": {
                    "tailwindcss": "3.4.0",
                    "typescript": "5.6.0",
                },
            }
        ),
    )
    _write(
        repo / "frontend" / "src" / "app" / "page.tsx",
        "export default function HomePage() { return <main>Hello</main>; }\n",
    )
    _write(
        repo / "docker-compose.yml",
        """services:
  postgres:
    image: postgres:16-alpine
  redis:
    image: redis:7-alpine
  chroma:
    image: chromadb/chroma:0.5.0
""",
    )
    _write(repo / "Dockerfile", "FROM python:3.11-slim\n")
    _write(repo / ".github" / "workflows" / "ci.yml", "name: CI\non: [push]\n")

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    profile = service.generate_profile(str(repo), repository_id="acme/fullstack-app")

    assert profile.repository_id == "acme/fullstack-app"
    assert profile.repository_name == "fullstack-app"

    lang_names = [lang.name for lang in profile.languages]
    assert set(lang_names) == {"python", "typescript"}

    framework_map = {item.name: item for item in profile.frameworks}
    assert {
        "FastAPI",
        "SQLAlchemy",
        "Alembic",
        "Pytest",
        "Pydantic",
        "Next.js",
        "React",
        "Tailwind CSS",
        "NextAuth.js",
        "Prisma",
    }.issubset(framework_map.keys())
    assert any(
        ev.source == "backend/requirements.txt"
        for ev in framework_map["FastAPI"].evidence
    )
    assert any(
        ev.source == "frontend/package.json"
        for ev in framework_map["Next.js"].evidence
    )

    tech_map = {item.name: item for item in profile.technologies}
    assert {
        "Docker",
        "Docker Compose",
        "GitHub Actions",
        "Node.js",
        "TypeScript",
        "Ollama",
        "Uvicorn",
    }.issubset(tech_map.keys())

    db_map = {item.name: item for item in profile.databases}
    assert {"PostgreSQL", "Redis", "ChromaDB", "SQL"}.issubset(db_map.keys())
    assert any(
        ev.source == "docker-compose.yml"
        for ev in db_map["Redis"].evidence
    )

    assert profile.package_managers == ["pip", "pnpm"]
    dep_names = {d.name for d in profile.dependencies}
    assert {"fastapi", "pydantic", "pytest", "next", "tailwindcss"}.issubset(dep_names)
    assert "not" not in dep_names

    entry_paths = {ep.path: ep for ep in profile.entry_points}
    assert "backend/app/main.py" in entry_paths
    assert entry_paths["backend/app/main.py"].kind == "api_server"
    assert "frontend/src/app/page.tsx" in entry_paths

    assert "docker-compose.yml" in profile.infrastructure_files
    assert "Dockerfile" in profile.infrastructure_files
    assert ".github/workflows/ci.yml" in profile.infrastructure_files
    assert "backend/db/schema.sql" in profile.database_files
    assert "README.md" in profile.documentation_files

    assert profile.readme.path == "README.md"
    assert profile.readme.title == "RepoMind Fullstack"
    assert profile.readme.headings == ["Architecture", "Setup"]
    assert "Not A Real Heading" not in profile.readme.headings
    assert "repository intelligence platform" in (profile.readme.summary or "")


def test_cross_ecosystem_dependencies_go_rust_jvm_php_ruby(tmp_path):
    repo = tmp_path / "polyglot"
    _write(
        repo / "go.mod",
        """module example.com/app

go 1.22

require (
\tgithub.com/gin-gonic/gin v1.10.0
\tgithub.com/jackc/pgx/v5 v5.6.0 // indirect
)

require github.com/redis/go-redis/v9 v9.5.1
""",
    )
    _write(repo / "cmd" / "api" / "main.go", "package main\nfunc main() {}\n")
    _write(
        repo / "rust-svc" / "Cargo.toml",
        """[package]
name = "rust-svc"

[dependencies]
axum = "0.7"
serde = { version = "1.0", features = ["derive"] }

[dev-dependencies]
tokio = "1"
""",
    )
    _write(repo / "rust-svc" / "src" / "main.rs", "fn main() {}\n")
    _write(
        repo / "java-svc" / "pom.xml",
        """<project xmlns="http://maven.apache.org/POM/4.0.0">
  <dependencies>
    <dependency>
      <groupId>org.springframework.boot</groupId>
      <artifactId>spring-boot-starter-web</artifactId>
      <version>3.3.0</version>
    </dependency>
    <dependency>
      <groupId>org.postgresql</groupId>
      <artifactId>postgresql</artifactId>
      <scope>runtime</scope>
    </dependency>
  </dependencies>
</project>
""",
    )
    _write(
        repo / "kotlin-svc" / "build.gradle.kts",
        'dependencies {\n  implementation("io.ktor:ktor-server:2.3.0")\n'
        '  testImplementation("org.junit.jupiter:junit-jupiter:5.10.0")\n}\n',
    )
    _write(repo / "kotlin-svc" / "src" / "App.kt", "fun main() {}\n")
    _write(
        repo / "php-app" / "composer.json",
        json.dumps({"require": {"php": "^8.3", "laravel/framework": "^11.0"}}),
    )
    _write(repo / "ruby-app" / "Gemfile", "gem 'rails', '~> 7.1'\n")
    _write(repo / "ruby-app" / "config.ru", "run Rails.application\n")

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    profile = service.generate_profile(str(repo))

    assert set(profile.package_managers) == {
        "bundler",
        "cargo",
        "composer",
        "go",
        "gradle",
        "maven",
    }

    dep_keys = {(d.package_manager, d.name, d.scope) for d in profile.dependencies}
    assert ("go", "github.com/gin-gonic/gin", "runtime") in dep_keys
    assert ("go", "github.com/jackc/pgx/v5", "indirect") in dep_keys
    assert ("go", "github.com/redis/go-redis/v9", "runtime") in dep_keys
    assert ("cargo", "axum", "runtime") in dep_keys
    assert ("cargo", "serde", "runtime") in dep_keys
    assert ("cargo", "tokio", "dev") in dep_keys
    assert ("maven", "org.springframework.boot:spring-boot-starter-web", "runtime") in dep_keys
    assert ("gradle", "io.ktor:ktor-server", "runtime") in dep_keys
    assert ("gradle", "org.junit.jupiter:junit-jupiter", "test") in dep_keys
    assert ("composer", "laravel/framework", "runtime") in dep_keys
    assert ("bundler", "rails", "runtime") in dep_keys

    frameworks = {f.name for f in profile.frameworks}
    expected_fw = {
        "Gin",
        "Axum",
        "Serde",
        "Tokio",
        "Spring Boot",
        "JUnit",
        "Laravel",
        "Ruby on Rails",
    }
    assert expected_fw <= frameworks
    databases = {d.name for d in profile.databases}
    assert {"PostgreSQL", "Redis"}.issubset(databases)

    assert "go.mod" in profile.configuration_files
    assert "kotlin-svc/build.gradle.kts" in profile.configuration_files
    assert "ruby-app/Gemfile" in profile.configuration_files
    assert any(ep.path == "cmd/api/main.go" for ep in profile.entry_points)


def test_false_positive_avoidance(tmp_path):
    repo = tmp_path / "plain-lib"
    _write(
        repo / "package.json",
        json.dumps(
            {
                "name": "plain-lib",
                "main": "dist/does-not-exist.js",
                "dependencies": {"zod": "^3.23.0"},
            }
        ),
    )
    _write(
        repo / "src" / "helper.py",
        "# Mentions FastAPI( and React and Next.js in comments only\n"
        "def add(a, b):\n"
        "    return a + b\n",
    )
    _write(
        repo / "tests" / "test_api.py",
        "from dummy import FastAPI\napp = FastAPI()\nif __name__ == '__main__':\n    pass\n",
    )

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    chunks = ChunkService().create_chunks(str(repo))["chunks"]
    profile = service.generate_profile(str(repo), chunks=chunks)

    framework_names = {f.name for f in profile.frameworks}
    assert "FastAPI" not in framework_names
    assert "Next.js" not in framework_names
    assert "React" not in framework_names
    assert profile.entry_points == []


def test_directory_tree_ignored_dirs_and_bounded_truncation(tmp_path):
    repo = tmp_path / "tree-repo"
    # Ignored directories must never appear
    _write(repo / ".git" / "config", "[core]\n")
    _write(repo / "node_modules" / "pkg" / "index.js", "module.exports = {};\n")
    _write(repo / "__pycache__" / "mod.pyc", "binary")
    _write(repo / "dist" / "bundle.js", "console.log(1);\n")

    # Many files in root + deep nested dirs
    _write(repo / "README.md", "# Tree Repo\n")
    _write(repo / "pyproject.toml", '[project]\nname = "tree-repo"\n')
    for idx in range(15):
        _write(repo / f"file_{idx:02d}.py", f"VAL = {idx}\n")

    _write(repo / "a" / "b" / "c" / "deep.py", "x = 1\n")

    service = RepositoryProfileService(
        storage_dir=tmp_path / "profiles",
        max_tree_depth=2,
        max_tree_nodes=5,
        max_files_per_dir=6,
    )
    profile = service.generate_profile(str(repo))
    tree = profile.directory_tree

    assert tree.path == "."
    assert tree.file_count == 18  # README + pyproject + 15 files + deep.py
    assert tree.truncated is True
    assert tree.omitted_file_count == 11
    assert "README.md" in tree.files
    assert "pyproject.toml" in tree.files
    assert all("\\" not in p for p in tree.files)

    sub_names = [child.name for child in tree.subdirectories]
    assert ".git" not in sub_names
    assert "node_modules" not in sub_names
    assert "dist" not in sub_names
    assert "__pycache__" not in sub_names
    assert "a" in sub_names

    # Depth 2 allows '.' (0) -> 'a' (1) -> 'b' (2), and 'c' (depth 3) is truncated
    node_a = tree.subdirectories[0]
    node_b = node_a.subdirectories[0]
    assert node_b.path == "a/b"
    assert node_b.truncated is True
    assert node_b.subdirectories == []


def test_secrets_binary_oversized_and_malformed_configs_handled_safely(tmp_path):
    repo = tmp_path / "edge-repo"
    _write(repo / ".env", "API_KEY=super_secret_token_value\n")
    _write(repo / ".env.local", "DB_PASS=secret\n")
    _write(repo / ".env.example", "API_KEY=\n")
    _write(repo / "credentials.json", '{"secret": "abc"}\n')
    _write(repo / "secrets.yaml", "token: xyz\n")
    _write(repo / "id_rsa", "PRIVATE KEY")
    _write(repo / "tls.key", "PRIVATE KEY")
    _write(repo / "package.json", "{ malformed json")
    _write(repo / "pyproject.toml", "[project\nbad toml =")
    _write(repo / "pom.xml", "<project><unclosed></project>")
    _write(repo / "huge.json", json.dumps({"payload": "x" * 2000}))

    binary_cfg = repo / "binary.json"
    binary_cfg.write_bytes(b"\x00\x01\x02\x03")

    service = RepositoryProfileService(
        storage_dir=tmp_path / "profiles",
        max_file_size_bytes=500,
    )
    profile = service.generate_profile(str(repo))
    serialized = json.dumps(profile.model_dump())

    for forbidden in (".env.local", "credentials.json", "secrets.yaml", "id_rsa", "tls.key"):
        assert forbidden not in serialized
    assert "super_secret_token_value" not in serialized
    assert ".env.example" in profile.configuration_files
    assert profile.file_statistics.skipped_files >= 5
    assert any("Malformed JSON" in w for w in profile.warnings)
    assert any("Malformed TOML" in w for w in profile.warnings)
    assert any("Malformed XML" in w for w in profile.warnings)


def test_deterministic_output_and_multi_repository_isolation(tmp_path):
    repo_a = tmp_path / "alice-app"
    _write(repo_a / "main.py", "def run():\n    return 1\n")
    _write(repo_a / "requirements.txt", "fastapi==0.115.0\n")

    repo_b = tmp_path / "bob-app"
    _write(repo_b / "index.ts", "export const ok = true;\n")
    _write(repo_b / "package.json", json.dumps({"dependencies": {"react": "19.0.0"}}))

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    _, path_a1 = service.generate_and_save_profile(str(repo_a), repository_id="alice/app")
    content_1 = path_a1.read_text(encoding="utf-8")
    _, path_a2 = service.generate_and_save_profile(str(repo_a), repository_id="alice/app")
    content_2 = path_a2.read_text(encoding="utf-8")
    assert content_1 == content_2

    _, path_b = service.generate_and_save_profile(str(repo_b), repository_id="bob/app")
    assert path_a1 != path_b

    loaded_a = service.load_profile("alice/app")
    loaded_b = service.load_profile("bob/app")
    assert loaded_a is not None and loaded_a.frameworks[0].name == "FastAPI"
    assert loaded_b is not None and loaded_b.frameworks[0].name == "React"

    assert service.delete_profile("alice/app") is True
    assert service.load_profile("alice/app") is None
    assert service.load_profile("bob/app") is not None


def test_indexing_workflow_creates_updates_and_deletes_profile(tmp_path):
    repo = tmp_path / "service-repo"
    _write(repo / "app.py", "from fastapi import FastAPI\napp = FastAPI()\n")
    _write(repo / "requirements.txt", "fastapi==0.115.0\n")

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_phase_2b3_indexing")

    from app.services.search.bm25_service import BM25IndexService

    indexing_service = RepositoryIndexingService.__new__(RepositoryIndexingService)
    indexing_service.chunk_service = ChunkService()
    indexing_service.profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    indexing_service.bm25_service = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexing_service.embedding_service = MagicMock()
    indexing_service.embedding_service.generate_embedding.return_value = [0.1, 0.9]
    indexing_service.chroma_service = MagicMock()
    indexing_service.chroma_service.collection = collection
    indexing_service.chroma_service.add_embedding.side_effect = (
        lambda chunk_id, embedding, document, metadata: collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )
    )

    first = indexing_service.index_repository(str(repo), repository_id="acme/service-repo")
    assert first["repository_id"] == "acme/service-repo"
    assert first["stored"] >= 2
    assert first["profile_path"] is not None

    profile_1 = indexing_service.get_repository_profile("acme/service-repo")
    assert profile_1 is not None
    assert {d.name for d in profile_1.dependencies} == {"fastapi"}
    assert profile_1.database_files == []

    # Re-index after adding SQL schema + SQLAlchemy
    _write(repo / "requirements.txt", "fastapi==0.115.0\nsqlalchemy==2.0.35\n")
    _write(repo / "schema.sql", "CREATE TABLE items (id INT);\n")

    indexing_service.index_repository(str(repo), repository_id="acme/service-repo")
    profile_2 = indexing_service.get_repository_profile("acme/service-repo")
    assert profile_2 is not None
    assert {d.name for d in profile_2.dependencies} == {"fastapi", "sqlalchemy"}
    assert profile_2.database_files == ["schema.sql"]

    # EmbeddingService also writes repo_profile.json
    emb_service = EmbeddingService.__new__(EmbeddingService)
    emb_service.chunk_service = ChunkService()
    emb_service.profile_service = RepositoryProfileService(
        storage_dir=tmp_path / "emb_profiles"
    )
    emb_service.bm25_service = BM25IndexService(storage_dir=tmp_path / "emb_bm25")
    emb_service.embedding_model = MagicMock()
    emb_service.embedding_model.generate_embedding.return_value = [0.2, 0.8]
    emb_service.chroma = MagicMock()
    emb_service.chroma.count_embeddings.return_value = 3
    emb_res = emb_service.create_embeddings(str(repo), repository_id="acme/emb-repo")
    assert emb_res["repository_name"] == "service-repo"
    assert emb_service.profile_service.load_profile("acme/emb-repo") is not None


def test_repositories_api_creates_serves_and_deletes_profile(tmp_path, monkeypatch):
    from app.api.v1 import repositories as repo_api
    from app.services.repository.current_repository_service import CurrentRepositoryService

    clone_dir = tmp_path / "clones" / "demo-api"
    _write(clone_dir / "main.py", "from fastapi import FastAPI\napp = FastAPI()\n")
    _write(clone_dir / "requirements.txt", "fastapi==0.115.0\n")

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_phase_2b3_api")

    from app.services.search.bm25_service import BM25IndexService

    test_indexing = RepositoryIndexingService.__new__(RepositoryIndexingService)
    test_indexing.chunk_service = ChunkService()
    test_indexing.profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    test_indexing.bm25_service = BM25IndexService(storage_dir=tmp_path / "bm25")
    test_indexing.embedding_service = MagicMock()
    test_indexing.embedding_service.generate_embedding.return_value = [0.3, 0.7]
    test_indexing.chroma_service = MagicMock()
    test_indexing.chroma_service.collection = collection
    test_indexing.chroma_service.add_embedding.side_effect = (
        lambda chunk_id, embedding, document, metadata: collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )
    )

    test_current_repo = CurrentRepositoryService()
    monkeypatch.setattr(test_current_repo, "FILE", tmp_path / "current_repository.json")

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=42,
        name="demo-api",
        full_name="acme/demo-api",
        owner="acme",
        description="Demo API",
        language="Python",
        stars=10,
        forks=2,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/acme/demo-api",
        clone_url="https://github.com/acme/demo-api.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    fake_clone = MagicMock()
    fake_clone.clone_repository.return_value = str(clone_dir)

    monkeypatch.setattr(repo_api, "github_service", fake_github)
    monkeypatch.setattr(repo_api, "clone_service", fake_clone)
    monkeypatch.setattr(repo_api, "current_repository_service", test_current_repo)
    monkeypatch.setattr(repo_api, "indexing_service", test_indexing)

    internal_secret = "test-profile-internal-secret"
    assertion_secret = "test-profile-assertion-secret"
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", internal_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = session_local()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    auth_headers = {
        "Authorization": f"Bearer {internal_secret}",
        "X-User-Identity-Assertion": create_user_identity_assertion(
            "demo-profile-user",
            username="acme",
            secret=assertion_secret,
        ),
    }

    try:
        with TestClient(app) as api_client:
            post_res = api_client.post(
                "/api/v1/repositories/public",
                json={"url": "https://github.com/acme/demo-api"},
                headers=auth_headers,
            )
            assert post_res.status_code == 200
            body = post_res.json()
            assert body["indexing"]["repository_id"] == "acme/demo-api"

            get_profile_res = api_client.get(
                "/api/v1/repositories/current/profile",
                headers=auth_headers,
            )
            assert get_profile_res.status_code == 200
            prof_json = get_profile_res.json()
            assert prof_json["repository_id"] == "acme/demo-api"
            assert prof_json["frameworks"][0]["name"] == "FastAPI"

            del_res = api_client.delete(
                "/api/v1/repositories/current",
                headers=auth_headers,
            )
            assert del_res.status_code == 200
            assert del_res.json()["success"] is True
            repo_api.clone_service.delete_repository.assert_called_once_with(
                "demo-api",
                storage_identity=42,
            )

            assert test_indexing.get_repository_profile("acme/demo-api") is None
            get_after_del = api_client.get(
                "/api/v1/repositories/current/profile",
                headers=auth_headers,
            )
            assert get_after_del.status_code == 200
            assert get_after_del.json() is None
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_large_repo_safety_limits_and_lazy_new_fallback(tmp_path, monkeypatch):
    from app.core.config import settings

    repo = tmp_path / "big-repo"
    for i in range(60):
        _write(repo / f"pkg_{i // 15}" / f"mod_{i:03d}.py", f"VAL = {i}\n")

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles", max_files=40)
    profile = service.generate_profile(str(repo))
    assert profile.file_statistics.total_files == 40
    assert profile.file_statistics.skipped_files == 20
    assert profile.file_statistics.skipped_reasons == {"max_files": 20}

    # Ensure profile JSON does not embed raw source file contents
    raw_json = json.dumps(profile.model_dump())
    assert "VAL = 0" not in raw_json

    # Verify __new__ lazy fallback works cleanly without setting profile_service explicitly
    monkeypatch.setattr(settings, "PROFILE_STORAGE_DIR", str(tmp_path / "lazy_profiles"))
    monkeypatch.setattr(settings, "BM25_STORAGE_DIR", str(tmp_path / "lazy_bm25"))
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_phase_2b3_lazy_new")

    indexing = RepositoryIndexingService.__new__(RepositoryIndexingService)
    indexing.chunk_service = ChunkService(max_files=10)
    indexing.embedding_service = MagicMock()
    indexing.embedding_service.generate_embedding.return_value = [0.5, 0.5]
    indexing.chroma_service = MagicMock()
    indexing.chroma_service.collection = collection
    indexing.chroma_service.add_embedding.side_effect = (
        lambda chunk_id, embedding, document, metadata: collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )
    )
    res = indexing.index_repository(str(repo), repository_id="org/big-repo")
    assert "lazy_profiles" in res["profile_path"]
    assert indexing.get_repository_profile("org/big-repo") is not None


def test_stage2c5_evidence_grounding_and_false_positive_rejection(tmp_path):
    repo = tmp_path / "strict-evidence"
    _write(
        repo / "README.md",
        "# CLI Tool\n\nPreviously migrated from Django, Redis, MongoDB, and Next.js.\n",
    )
    _write(
        repo / "src" / "cli.py",
        "# Mentions fastapi and django and redis in comments\n"
        'DOC = "Uses celery and sqlite3 in prose only"\n'
        "def run():\n"
        "    return 42\n",
    )
    _write(repo / "manage.py", "def main():\n    return 0\n")
    # Test fixture manifests must NOT pollute project technologies/databases
    _write(
        repo / "tests" / "fixtures" / "package.json",
        json.dumps({"dependencies": {"next": "15.0.0", "react": "19.0.0", "mongodb": "6.0.0"}}),
    )
    _write(
        repo / "tests" / "fixtures" / "requirements.txt",
        "django==5.1.0\ncelery==5.4.0\n",
    )
    # Non-DB sidecar containers in docker-compose must NOT fabricate databases;
    # real DB service postgres:16-alpine MUST be detected.
    _write(
        repo / "docker-compose.yml",
        """services:
  exporter:
    image: prometheuscommunity/postgres-exporter:latest
  redis_ui:
    image: rediscommander/redis-commander:latest
  mongo_ui:
    image: mongo-express:1.0.2
  primary_db:
    image: postgres:16-alpine
""",
    )
    # Java coordinate boundary trap: unrelated groupId or substring traps must NOT match.
    _write(
        repo / "pom.xml",
        """<project xmlns="http://maven.apache.org/POM/4.0.0">
  <dependencies>
    <dependency>
      <groupId>com.acme</groupId>
      <artifactId>spring-boot-starter-web</artifactId>
    </dependency>
    <dependency>
      <groupId>com.acme</groupId>
      <artifactId>not-spring-boot-utils</artifactId>
    </dependency>
    <dependency>
      <groupId>com.acme</groupId>
      <artifactId>my-postgresql-stub</artifactId>
    </dependency>
  </dependencies>
</project>
""",
    )
    # Malformed package.json must NOT fabricate Node.js
    _write(repo / "package.json", "{ invalid json")
    # Minimal non-NextJS app/page.tsx should NOT claim "Next.js root entry-point"
    _write(repo / "src" / "app" / "page.tsx", "export default function Page() { return null; }\n")

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    profile = service.generate_profile(str(repo), repository_id="acme/strict-evidence")

    all_names = {
        *(item.name for item in profile.frameworks),
        *(item.name for item in profile.technologies),
        *(item.name for item in profile.databases),
    }
    for forbidden in (
        "Django",
        "Next.js",
        "React",
        "Celery",
        "FastAPI",
        "Spring Boot",
        "Redis",
        "MongoDB",
        "Node.js",
    ):
        assert forbidden not in all_names
    assert "PostgreSQL" in {item.name for item in profile.databases}
    assert any(
        ev.source == "docker-compose.yml" and "postgres:16-alpine" in ev.detail
        for db in profile.databases
        if db.name == "PostgreSQL"
        for ev in db.evidence
    )

    ep_map = {ep.path: ep for ep in profile.entry_points}
    assert ep_map["manage.py"].kind == "cli_or_runner"
    assert "Django" not in ep_map["manage.py"].reason
    assert ep_map["src/app/page.tsx"].reason != "Next.js root entry-point file"


def test_stage2c5_consistent_categories_no_ts_duplication_and_empty_categories(tmp_path):
    repo = tmp_path / "categorized-app"
    _write(
        repo / "requirements.txt",
        "fastapi==0.115.0\nuvicorn==0.30.0\nhttpx==0.27.2\npandas==2.2.3\n",
    )
    _write(
        repo / "frontend" / "package.json",
        json.dumps(
            {
                "dependencies": {"react": "19.0.0"},
                "devDependencies": {
                    "typescript": "5.6.0",
                    "vite": "5.4.0",
                    "eslint": "9.0.0",
                },
            }
        ),
    )
    _write(repo / "backend" / "main.py", "from fastapi import FastAPI\napp = FastAPI()\n")
    _write(repo / "frontend" / "src" / "main.tsx", "export const ok = true;\n")

    service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    profile = service.generate_profile(str(repo), repository_id="acme/categorized-app")
    dumped = profile.model_dump()

    # Empty categories serialize consistently as empty lists (never fabricated)
    assert dumped["databases"] == []
    assert dumped["infrastructure_files"] == []
    assert dumped["database_files"] == []

    # TypeScript, Vite, ESLint live cleanly in technologies (not duplicated in frameworks)
    fw_names = {item.name for item in profile.frameworks}
    tech_by_name = {item.name: item for item in profile.technologies}
    assert "FastAPI" in fw_names
    assert "React" in fw_names
    assert "TypeScript" not in fw_names
    assert "Vite" not in fw_names
    assert "ESLint" not in fw_names

    assert tech_by_name["TypeScript"].category == "language_tooling"
    assert tech_by_name["Vite"].category == "build_tool"
    assert tech_by_name["ESLint"].category == "linter"
    assert tech_by_name["HTTPX"].category == "http_client"
    assert tech_by_name["pandas"].category == "data_processing"
