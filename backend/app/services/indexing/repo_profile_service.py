import hashlib
import json
import logging
import re
import shutil
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from app.core.config import settings
from app.schemas.repo_profile import (
    DependencyEntry,
    DetectedTechnology,
    DirectoryNode,
    EntryPointInfo,
    EvidenceItem,
    FileStatistics,
    LanguageSummary,
    ReadmeSummary,
    RepositoryProfile,
)
from app.services.chunking.language_chunkers import detect_language
from app.services.parser.file_parser import (
    FileDiscoveryResult,
    FileParser,
    ParsedFileInfo,
)

logger = logging.getLogger(__name__)

_EXTRA_MANIFEST_FILENAMES = ("go.mod", "build.gradle", "build.gradle.kts", "Gemfile")

_PYTHON_FRAMEWORK_PACKAGES: dict[str, tuple[str, str]] = {
    "fastapi": ("FastAPI", "backend_framework"),
    "django": ("Django", "backend_framework"),
    "flask": ("Flask", "backend_framework"),
    "starlette": ("Starlette", "backend_framework"),
    "litestar": ("Litestar", "backend_framework"),
    "tornado": ("Tornado", "backend_framework"),
    "aiohttp": ("aiohttp", "backend_framework"),
    "pydantic": ("Pydantic", "validation"),
    "pydantic-settings": ("Pydantic", "validation"),
    "sqlalchemy": ("SQLAlchemy", "orm"),
    "sqlmodel": ("SQLModel", "orm"),
    "alembic": ("Alembic", "database_migration"),
    "pytest": ("Pytest", "testing"),
    "langchain": ("LangChain", "ai_framework"),
    "langchain-community": ("LangChain", "ai_framework"),
    "langchain-openai": ("LangChain", "ai_framework"),
    "sentence-transformers": ("Sentence Transformers", "ai_ml"),
    "torch": ("PyTorch", "ai_ml"),
    "tensorflow": ("TensorFlow", "ai_ml"),
    "scikit-learn": ("scikit-learn", "ai_ml"),
    "celery": ("Celery", "task_queue"),
    "typer": ("Typer", "cli_framework"),
    "click": ("Click", "cli_framework"),
}

_PYTHON_TECH_PACKAGES: dict[str, tuple[str, str]] = {
    "uvicorn": ("Uvicorn", "asgi_server"),
    "gunicorn": ("Gunicorn", "wsgi_server"),
    "httpx": ("HTTPX", "http_client"),
    "requests": ("Requests", "http_client"),
    "ollama": ("Ollama", "llm_runtime"),
    "openai": ("OpenAI SDK", "llm_sdk"),
    "ruff": ("Ruff", "linter"),
    "mypy": ("mypy", "type_checker"),
    "gitpython": ("GitPython", "git_integration"),
    "numpy": ("NumPy", "scientific_computing"),
    "pandas": ("pandas", "data_processing"),
}

_PYTHON_DB_PACKAGES: dict[str, str] = {
    "psycopg2": "PostgreSQL",
    "psycopg2-binary": "PostgreSQL",
    "psycopg": "PostgreSQL",
    "asyncpg": "PostgreSQL",
    "pymysql": "MySQL",
    "mysql-connector-python": "MySQL",
    "mysqlclient": "MySQL",
    "aiosqlite": "SQLite",
    "pymongo": "MongoDB",
    "motor": "MongoDB",
    "redis": "Redis",
    "chromadb": "ChromaDB",
    "qdrant-client": "Qdrant",
    "pinecone": "Pinecone",
    "pinecone-client": "Pinecone",
}

_JS_FRAMEWORK_PACKAGES: dict[str, tuple[str, str]] = {
    "next": ("Next.js", "fullstack_framework"),
    "react": ("React", "frontend_framework"),
    "react-dom": ("React", "frontend_framework"),
    "react-native": ("React Native", "mobile_framework"),
    "expo": ("Expo", "mobile_framework"),
    "vue": ("Vue.js", "frontend_framework"),
    "nuxt": ("Nuxt", "fullstack_framework"),
    "@angular/core": ("Angular", "frontend_framework"),
    "svelte": ("Svelte", "frontend_framework"),
    "@sveltejs/kit": ("SvelteKit", "fullstack_framework"),
    "express": ("Express.js", "backend_framework"),
    "@nestjs/core": ("NestJS", "backend_framework"),
    "fastify": ("Fastify", "backend_framework"),
    "hono": ("Hono", "backend_framework"),
    "koa": ("Koa", "backend_framework"),
    "tailwindcss": ("Tailwind CSS", "css_framework"),
    "next-auth": ("NextAuth.js", "authentication"),
    "@auth/core": ("Auth.js", "authentication"),
    "prisma": ("Prisma", "orm"),
    "@prisma/client": ("Prisma", "orm"),
    "drizzle-orm": ("Drizzle ORM", "orm"),
    "typeorm": ("TypeORM", "orm"),
    "vitest": ("Vitest", "testing"),
    "jest": ("Jest", "testing"),
    "@playwright/test": ("Playwright", "testing"),
    "cypress": ("Cypress", "testing"),
}

_JS_TECH_PACKAGES: dict[str, tuple[str, str]] = {
    "vite": ("Vite", "build_tool"),
    "webpack": ("Webpack", "build_tool"),
    "eslint": ("ESLint", "linter"),
    "typescript": ("TypeScript", "language_tooling"),
}

_JS_DB_PACKAGES: dict[str, str] = {
    "pg": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "mysql2": "MySQL",
    "sqlite3": "SQLite",
    "better-sqlite3": "SQLite",
    "mongoose": "MongoDB",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "ioredis": "Redis",
    "chromadb": "ChromaDB",
    "@pinecone-database/pinecone": "Pinecone",
    "@qdrant/js-client-rest": "Qdrant",
}

_GO_FRAMEWORK_PREFIXES: tuple[tuple[str, str, str], ...] = (
    ("github.com/gin-gonic/gin", "Gin", "backend_framework"),
    ("github.com/gofiber/fiber", "Fiber", "backend_framework"),
    ("github.com/labstack/echo", "Echo", "backend_framework"),
    ("github.com/gorilla/mux", "Gorilla Mux", "backend_framework"),
    ("github.com/go-chi/chi", "Chi", "backend_framework"),
    ("gorm.io/gorm", "GORM", "orm"),
    ("github.com/stretchr/testify", "Testify", "testing"),
)

_GO_DB_PREFIXES: tuple[tuple[str, str], ...] = (
    ("github.com/jackc/pgx", "PostgreSQL"),
    ("github.com/lib/pq", "PostgreSQL"),
    ("github.com/go-sql-driver/mysql", "MySQL"),
    ("github.com/mattn/go-sqlite3", "SQLite"),
    ("go.mongodb.org/mongo-driver", "MongoDB"),
    ("github.com/redis/go-redis", "Redis"),
    ("github.com/go-redis/redis", "Redis"),
)

_RUST_FRAMEWORK_PACKAGES: dict[str, tuple[str, str]] = {
    "actix-web": ("Actix Web", "backend_framework"),
    "axum": ("Axum", "backend_framework"),
    "rocket": ("Rocket", "backend_framework"),
    "warp": ("Warp", "backend_framework"),
    "tokio": ("Tokio", "async_runtime"),
    "serde": ("Serde", "serialization"),
    "sqlx": ("SQLx", "orm"),
    "diesel": ("Diesel", "orm"),
}

_COMPOSE_DB_IMAGE_EXACT: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgis": "PostgreSQL",
    "pgvector": "PostgreSQL",
    "timescaledb": "PostgreSQL",
    "timescaledb-ha": "PostgreSQL",
    "redis": "Redis",
    "redis-stack": "Redis",
    "redis-stack-server": "Redis",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "mongodb-community-server": "MongoDB",
    "mysql": "MySQL",
    "mysql-server": "MySQL",
    "mariadb": "MariaDB",
    "chroma": "ChromaDB",
    "chromadb": "ChromaDB",
    "qdrant": "Qdrant",
    "sqlite": "SQLite",
}

_COMPOSE_NON_DB_SUFFIXES = (
    "-exporter",
    "-commander",
    "-express",
    "-admin",
    "-ui",
    "-client",
    "-proxy",
    "-backup",
    "-monitor",
    "-operator",
    "-cli",
)


def _match_java_framework(coord_low: str) -> tuple[str, str] | None:
    group, _, artifact = coord_low.partition(":")
    if not group or not artifact:
        return None
    if group == "org.springframework.boot" and (
        artifact == "spring-boot" or artifact.startswith("spring-boot-")
    ):
        return ("Spring Boot", "backend_framework")
    if group == "io.quarkus" or group.startswith("io.quarkus."):
        return ("Quarkus", "backend_framework")
    if group == "io.micronaut" or group.startswith("io.micronaut."):
        return ("Micronaut", "backend_framework")
    if group == "org.hibernate" or group.startswith("org.hibernate."):
        return ("Hibernate", "orm")
    if group in {"org.junit", "junit"} or group.startswith("org.junit."):
        return ("JUnit", "testing")
    return None


def _match_java_database(coord_low: str) -> str | None:
    group, _, artifact = coord_low.partition(":")
    if (group == "org.postgresql" and artifact.startswith("postgresql")) or (
        coord_low == "postgresql:postgresql"
    ):
        return "PostgreSQL"
    if group in {"com.mysql", "mysql"} and artifact.startswith("mysql-connector"):
        return "MySQL"
    if group == "org.xerial" and artifact == "sqlite-jdbc":
        return "SQLite"
    if group == "org.mongodb" and artifact.startswith("mongodb-driver"):
        return "MongoDB"
    if (group == "redis.clients" and artifact == "jedis") or (
        group == "io.lettuce" and artifact == "lettuce-core"
    ):
        return "Redis"
    return None


_IMPORTANT_FILENAMES = {
    "readme.md",
    "readme.mdx",
    "package.json",
    "tsconfig.json",
    "pyproject.toml",
    "requirements.txt",
    "go.mod",
    "cargo.toml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "composer.json",
    "gemfile",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    ".env.example",
    ".gitignore",
    "alembic.ini",
    "main.py",
    "app.py",
    "server.py",
    "run.py",
    "manage.py",
    "main.go",
    "main.rs",
    "program.cs",
    "config.ru",
}

_STATIC_ENTRY_FILENAMES = {
    "main.py": ("api_or_app", "Python main module"),
    "app.py": ("api_or_app", "Python app entry point"),
    "server.py": ("api_server", "Python server entry point"),
    "run.py": ("cli_or_runner", "Python runner script"),
    "manage.py": ("django_cli", "Django management entry point"),
    "wsgi.py": ("wsgi_app", "WSGI entry point"),
    "asgi.py": ("asgi_app", "ASGI entry point"),
    "__main__.py": ("python_module_main", "Python package __main__ entry point"),
    "main.go": ("cli_or_server", "Go main package entry point"),
    "main.rs": ("cli_or_server", "Rust binary entry point"),
    "lib.rs": ("library_root", "Rust library crate root"),
    "program.cs": ("application_entry", ".NET Program entry point"),
    "config.ru": ("rack_entry", "Ruby Rack configuration entry point"),
    "main.c": ("cli_or_app", "C main entry point"),
    "main.cpp": ("cli_or_app", "C++ main entry point"),
}

_PEP508_NAME_RE = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?"
    r"\s*(?:$|((?:===|==|>=|<=|!=|~=|>|<|@).*))$"
)


def _is_test_path(rel_posix: str) -> bool:
    parts = rel_posix.lower().split("/")
    name = parts[-1]
    return (
        any(p in {"test", "tests", "__tests__", "spec", "specs"} for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith(
            ("_test.py", ".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".spec.ts", ".spec.js")
        )
    )


def _normalize_py_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _safe_slug_for_repo(repository_id: str) -> str:
    cleaned = repository_id.strip() or "repository"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", cleaned).strip("._-") or "repo"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"{slug[:60]}__{digest}"


def _is_important_file(rel_posix: str, name_lower: str) -> bool:
    if name_lower in _IMPORTANT_FILENAMES:
        return True
    if name_lower.startswith(("dockerfile.", "requirements-", "requirements_", "next.config.")):
        return True
    if rel_posix.lower().startswith(".github/workflows/"):
        return True
    return rel_posix.lower() in {
        "app/main.py",
        "src/main.py",
        "backend/app/main.py",
        "src/index.ts",
        "src/index.js",
        "src/server.ts",
        "src/app/layout.tsx",
        "src/app/page.tsx",
        "app/layout.tsx",
        "app/page.tsx",
    }


class _EvidenceAccumulator:
    def __init__(self) -> None:
        self._items: dict[str, tuple[str, list[EvidenceItem], set[tuple[str, str]]]] = {}

    def add(self, name: str, category: str, source: str, detail: str) -> None:
        clean_name = name.strip()
        clean_cat = category.strip()
        clean_source = source.strip()
        clean_detail = detail.strip()
        if not clean_name or not clean_cat or not clean_source or not clean_detail:
            return
        if clean_name not in self._items:
            self._items[clean_name] = (clean_cat, [], set())
        _, ev_list, seen = self._items[clean_name]
        key = (clean_source, clean_detail)
        if key not in seen and len(ev_list) < 8:
            seen.add(key)
            ev_list.append(EvidenceItem(source=clean_source, detail=clean_detail))

    def to_sorted_list(self) -> list[DetectedTechnology]:
        return [
            DetectedTechnology(name=name, category=cat, evidence=ev_list)
            for name, (cat, ev_list, _) in sorted(
                self._items.items(),
                key=lambda item: item[0].lower(),
            )
            if ev_list
        ]


class RepositoryProfileService:
    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        max_files: int | None = None,
        max_file_size_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_tree_depth: int = 4,
        max_tree_nodes: int = 200,
        max_files_per_dir: int = 20,
    ) -> None:
        self.storage_dir = Path(
            settings.PROFILE_STORAGE_DIR if storage_dir is None else storage_dir
        )
        self.max_files = settings.INDEX_MAX_FILES if max_files is None else max_files
        self.max_file_size_bytes = (
            settings.INDEX_MAX_FILE_SIZE_BYTES
            if max_file_size_bytes is None
            else max_file_size_bytes
        )
        self.max_total_bytes = (
            settings.INDEX_MAX_TOTAL_BYTES if max_total_bytes is None else max_total_bytes
        )
        self.max_tree_depth = max(1, int(max_tree_depth))
        self.max_tree_nodes = max(10, int(max_tree_nodes))
        self.max_files_per_dir = max(5, int(max_files_per_dir))
        self.parser = FileParser(
            max_files=self.max_files,
            max_file_size_bytes=self.max_file_size_bytes,
            max_total_bytes=self.max_total_bytes,
        )

    def get_profile_path(self, repository_id: str) -> Path:
        return self.storage_dir / _safe_slug_for_repo(repository_id) / "repo_profile.json"

    def save_profile(self, profile: RepositoryProfile) -> Path:
        target = self.get_profile_path(profile.repository_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".json.tmp")
        payload = json.dumps(profile.model_dump(), indent=2, sort_keys=False)
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        tmp_path.replace(target)
        return target

    def load_profile(self, repository_id: str) -> RepositoryProfile | None:
        target = self.get_profile_path(repository_id)
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return RepositoryProfile.model_validate(data)
        except Exception as exc:
            logger.warning("Failed to load repository profile at %s: %s", target, exc)
            return None

    def delete_profile(self, repository_id: str) -> bool:
        repo_dir = self.get_profile_path(repository_id).parent
        if not repo_dir.exists():
            return False
        shutil.rmtree(repo_dir)
        return True

    def generate_and_save_profile(
        self,
        repository_path: str,
        repository_id: str | None = None,
        *,
        discovery: FileDiscoveryResult | None = None,
        chunks: list[dict] | None = None,
    ) -> tuple[RepositoryProfile, Path]:
        profile = self.generate_profile(
            repository_path,
            repository_id=repository_id,
            discovery=discovery,
            chunks=chunks,
        )
        saved_path = self.save_profile(profile)
        return profile, saved_path

    def _safe_read_text(
        self,
        file_path: Path,
        rel_path: str,
        warnings: list[str],
    ) -> str | None:
        if file_path.is_symlink():
            return None
        if self.parser.is_secret_or_excluded_file(file_path) is not None:
            return None
        try:
            file_size = file_path.stat().st_size
        except OSError as exc:
            warnings.append(f"Unable to inspect '{rel_path}': {exc}")
            return None
        if self.max_file_size_bytes > 0 and file_size > self.max_file_size_bytes:
            warnings.append(
                f"Skipped reading manifest '{rel_path}': exceeds max_file_size_bytes "
                f"({file_size} > {self.max_file_size_bytes})."
            )
            return None
        if self.parser.is_binary_file(file_path):
            warnings.append(f"Skipped reading '{rel_path}': binary content detected.")
            return None
        try:
            return file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            warnings.append(f"Unable to read '{rel_path}': {exc}")
            return None

    def _discover_extra_manifests(
        self,
        repository: Path,
        files: list[ParsedFileInfo],
    ) -> dict[str, Path]:
        """
        Safely inspect repo root and discovered active directories for manifests not covered
        by FileParser (e.g., go.mod, build.gradle, Gemfile), without entering ignored dirs.
        """
        extra: dict[str, Path] = {}
        candidate_dirs: set[str] = {""}
        try:
            for entry in sorted(repository.iterdir(), key=lambda p: p.name):
                if (
                    entry.is_dir()
                    and not entry.is_symlink()
                    and not self.parser.is_ignored_directory(entry.name)
                ):
                    candidate_dirs.add(entry.name)
        except OSError:
            pass
        for f in files:
            parts = f.relative_path.split("/")[:-1]
            for idx in range(len(parts)):
                candidate_dirs.add("/".join(parts[: idx + 1]))

        for rel_dir in sorted(candidate_dirs):
            parts = [p for p in rel_dir.split("/") if p]
            if any(self.parser.is_ignored_directory(part) for part in parts):
                continue
            dir_path = repository.joinpath(*parts) if parts else repository
            for fname in _EXTRA_MANIFEST_FILENAMES:
                fpath = dir_path / fname
                if fpath.is_file() and not fpath.is_symlink():
                    rel_posix = f"{rel_dir}/{fname}" if rel_dir else fname
                    if self.parser.is_secret_or_excluded_file(fpath) is None:
                        extra[rel_posix] = fpath.resolve()
        return extra

    def _build_directory_tree(
        self,
        files: list[ParsedFileInfo],
    ) -> DirectoryNode:
        dir_files: dict[str, list[str]] = {"": []}
        dir_subdirs: dict[str, set[str]] = {"": set()}
        subtree_file_counts: dict[str, int] = {"": 0}
        subtree_important: dict[str, list[str]] = {"": []}

        for finfo in sorted(files, key=lambda item: item.relative_path):
            rel = finfo.relative_path
            parts = rel.split("/")
            parent_rel = "/".join(parts[:-1])

            cur_dir = ""
            subtree_file_counts[""] += 1
            if _is_important_file(rel, finfo.path.name.lower()):
                subtree_important[""].append(rel)

            for part in parts[:-1]:
                next_dir = f"{cur_dir}/{part}" if cur_dir else part
                dir_subdirs.setdefault(cur_dir, set()).add(next_dir)
                dir_subdirs.setdefault(next_dir, set())
                dir_files.setdefault(next_dir, [])
                subtree_file_counts[next_dir] = subtree_file_counts.get(next_dir, 0) + 1
                imp_list = subtree_important.setdefault(next_dir, [])
                if _is_important_file(rel, finfo.path.name.lower()):
                    imp_list.append(rel)
                cur_dir = next_dir

            dir_files.setdefault(parent_rel, []).append(rel)

        nodes_emitted = 0

        def _build_node(rel_dir: str, depth: int) -> DirectoryNode:
            nonlocal nodes_emitted
            nodes_emitted += 1
            direct_files = sorted(dir_files.get(rel_dir, []))
            sub_paths = sorted(dir_subdirs.get(rel_dir, set()))
            truncated = False

            if len(direct_files) > self.max_files_per_dir:
                important_set = {
                    p for p in direct_files if _is_important_file(p, Path(p).name.lower())
                }
                prioritized = sorted(important_set) + [
                    p for p in direct_files if p not in important_set
                ]
                shown_files = prioritized[: self.max_files_per_dir]
                omitted = len(direct_files) - len(shown_files)
                truncated = True
            else:
                shown_files = direct_files
                omitted = 0

            children: list[DirectoryNode] = []
            if sub_paths and depth < self.max_tree_depth:
                for sub_rel in sub_paths:
                    if nodes_emitted >= self.max_tree_nodes:
                        truncated = True
                        break
                    children.append(_build_node(sub_rel, depth + 1))
            elif sub_paths:
                truncated = True

            node_name = "." if not rel_dir else rel_dir.rsplit("/", 1)[-1]
            node_path = "." if not rel_dir else rel_dir
            imp_files = subtree_important.get(rel_dir, [])[:15]

            return DirectoryNode(
                name=node_name,
                path=node_path,
                file_count=subtree_file_counts.get(rel_dir, 0),
                directory_count=len(sub_paths),
                important_files=imp_files,
                files=shown_files,
                omitted_file_count=omitted,
                subdirectories=children,
                truncated=truncated,
            )

        return _build_node("", 0)

    def _parse_package_json(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
        warnings: list[str],
        js_entry_candidates: list[tuple[str, str, str]],
        malformed_manifests: set[str] | None = None,
    ) -> None:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            warnings.append(f"Malformed JSON in '{rel_path}': {exc.msg}")
            if malformed_manifests is not None:
                malformed_manifests.add(rel_path)
            return
        if not isinstance(data, dict):
            warnings.append(f"Unexpected non-object JSON in '{rel_path}'.")
            if malformed_manifests is not None:
                malformed_manifests.add(rel_path)
            return

        pm = "npm"
        pm_raw = data.get("packageManager")
        if isinstance(pm_raw, str):
            pm_name = pm_raw.split("@", 1)[0].strip().lower()
            if pm_name in {"npm", "pnpm", "yarn", "bun"}:
                pm = pm_name
        package_managers.add(pm)

        scope_map = (
            ("dependencies", "runtime"),
            ("devDependencies", "dev"),
            ("peerDependencies", "peer"),
            ("optionalDependencies", "optional"),
        )
        for field_name, scope in scope_map:
            section = data.get(field_name)
            if isinstance(section, dict):
                for pkg_name, ver in sorted(section.items()):
                    if isinstance(pkg_name, str) and pkg_name.strip():
                        deps.append(
                            DependencyEntry(
                                name=pkg_name.strip(),
                                version=str(ver) if ver is not None else None,
                                ecosystem="javascript",
                                package_manager=pm,
                                scope=scope,
                                source=rel_path,
                            )
                        )

        parent_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
        for key in ("main", "module"):
            target = data.get(key)
            if isinstance(target, str) and target.strip():
                cleaned = target.strip().lstrip("./")
                full_rel = f"{parent_dir}/{cleaned}" if parent_dir else cleaned
                js_entry_candidates.append(
                    (full_rel, "package_entry", f"package.json '{key}' target")
                )

    def _parse_requirements_txt(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
    ) -> None:
        package_managers.add("pip")
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or line.startswith(("-", "--")):
                continue
            line = line.split(";", 1)[0].strip()
            if not line:
                continue
            m = _PEP508_NAME_RE.match(line)
            if not m:
                continue
            pkg_name = m.group(1)
            ver = (m.group(2) or "").strip() or None
            scope = (
                "dev"
                if any(tok in rel_path.lower() for tok in ("dev", "test", "lint"))
                else "runtime"
            )
            deps.append(
                DependencyEntry(
                    name=pkg_name,
                    version=ver,
                    ecosystem="python",
                    package_manager="pip",
                    scope=scope,
                    source=rel_path,
                )
            )

    def _parse_pyproject_toml(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
        warnings: list[str],
    ) -> None:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            warnings.append(f"Malformed TOML in '{rel_path}': {exc}")
            return

        tool = data.get("tool", {}) if isinstance(data.get("tool"), dict) else {}
        if "poetry" in tool:
            pm = "poetry"
        elif "uv" in tool:
            pm = "uv"
        else:
            pm = "pip"
        package_managers.add(pm)

        project = data.get("project", {}) if isinstance(data.get("project"), dict) else {}
        for req in project.get("dependencies", []) or []:
            if isinstance(req, str):
                cleaned = req.split(";", 1)[0].strip()
                m = _PEP508_NAME_RE.match(cleaned)
                if m:
                    deps.append(
                        DependencyEntry(
                            name=m.group(1),
                            version=m.group(2).strip() or None,
                            ecosystem="python",
                            package_manager=pm,
                            scope="runtime",
                            source=rel_path,
                        )
                    )

        opt_deps = project.get("optional-dependencies", {})
        if isinstance(opt_deps, dict):
            for group_name, reqs in sorted(opt_deps.items()):
                if not isinstance(reqs, list):
                    continue
                scope = "dev" if group_name in {"dev", "test", "tests", "lint"} else "optional"
                for req in reqs:
                    if isinstance(req, str):
                        cleaned = req.split(";", 1)[0].strip()
                        m = _PEP508_NAME_RE.match(cleaned)
                        if m:
                            deps.append(
                                DependencyEntry(
                                    name=m.group(1),
                                    version=m.group(2).strip() or None,
                                    ecosystem="python",
                                    package_manager=pm,
                                    scope=scope,
                                    source=rel_path,
                                )
                            )

        dep_groups = data.get("dependency-groups", {})
        if isinstance(dep_groups, dict):
            for group_name, reqs in sorted(dep_groups.items()):
                if not isinstance(reqs, list):
                    continue
                for req in reqs:
                    if isinstance(req, str):
                        cleaned = req.split(";", 1)[0].strip()
                        m = _PEP508_NAME_RE.match(cleaned)
                        if m:
                            deps.append(
                                DependencyEntry(
                                    name=m.group(1),
                                    version=m.group(2).strip() or None,
                                    ecosystem="python",
                                    package_manager=pm,
                                    scope=f"group:{group_name}",
                                    source=rel_path,
                                )
                            )

        poetry = tool.get("poetry", {}) if isinstance(tool.get("poetry"), dict) else {}
        poetry_deps = poetry.get("dependencies", {})
        if isinstance(poetry_deps, dict):
            for pkg_name, spec in sorted(poetry_deps.items()):
                if pkg_name.lower() == "python":
                    continue
                ver = (
                    spec.get("version")
                    if isinstance(spec, dict)
                    else (str(spec) if spec is not None else None)
                )
                deps.append(
                    DependencyEntry(
                        name=pkg_name,
                        version=ver,
                        ecosystem="python",
                        package_manager="poetry",
                        scope="runtime",
                        source=rel_path,
                    )
                )

    def _parse_go_mod(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
    ) -> None:
        package_managers.add("go")
        in_require_block = False
        for raw_line in text.splitlines():
            code = raw_line.split("//", 1)[0].strip()
            indirect = "// indirect" in raw_line
            if not code:
                continue
            if code.startswith("require ("):
                in_require_block = True
                continue
            if in_require_block:
                if code == ")":
                    in_require_block = False
                    continue
                parts = code.split()
                if parts:
                    deps.append(
                        DependencyEntry(
                            name=parts[0],
                            version=parts[1] if len(parts) > 1 else None,
                            ecosystem="go",
                            package_manager="go",
                            scope="indirect" if indirect else "runtime",
                            source=rel_path,
                        )
                    )
            elif code.startswith("require "):
                parts = code[len("require ") :].strip().split()
                if parts and parts[0] != "(":
                    deps.append(
                        DependencyEntry(
                            name=parts[0],
                            version=parts[1] if len(parts) > 1 else None,
                            ecosystem="go",
                            package_manager="go",
                            scope="indirect" if indirect else "runtime",
                            source=rel_path,
                        )
                    )

    def _parse_cargo_toml(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
        warnings: list[str],
    ) -> None:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            warnings.append(f"Malformed TOML in '{rel_path}': {exc}")
            return

        package_managers.add("cargo")
        sections = [
            (data.get("dependencies"), "runtime"),
            (data.get("dev-dependencies"), "dev"),
            (data.get("build-dependencies"), "build"),
        ]
        ws = data.get("workspace")
        if isinstance(ws, dict):
            sections.append((ws.get("dependencies"), "workspace"))

        for section, scope in sections:
            if not isinstance(section, dict):
                continue
            for pkg_name, spec in sorted(section.items()):
                ver = (
                    spec.get("version")
                    if isinstance(spec, dict)
                    else (str(spec) if isinstance(spec, str) else None)
                )
                deps.append(
                    DependencyEntry(
                        name=pkg_name,
                        version=ver,
                        ecosystem="rust",
                        package_manager="cargo",
                        scope=scope,
                        source=rel_path,
                    )
                )

    def _parse_pom_xml(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
        warnings: list[str],
    ) -> None:
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            warnings.append(f"Malformed XML in '{rel_path}': {exc}")
            return

        package_managers.add("maven")
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag != "dependency":
                continue
            group_id = ""
            artifact_id = ""
            version = None
            scope = "runtime"
            for child in elem:
                ctag = child.tag.rsplit("}", 1)[-1]
                val = (child.text or "").strip()
                if ctag == "groupId":
                    group_id = val
                elif ctag == "artifactId":
                    artifact_id = val
                elif ctag == "version" and val:
                    version = val
                elif ctag == "scope" and val:
                    scope = val
            if artifact_id:
                full_name = f"{group_id}:{artifact_id}" if group_id else artifact_id
                deps.append(
                    DependencyEntry(
                        name=full_name,
                        version=version,
                        ecosystem="java",
                        package_manager="maven",
                        scope=scope,
                        source=rel_path,
                    )
                )

    def _parse_gradle(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
    ) -> None:
        package_managers.add("gradle")
        grad_re = re.compile(
            r"^\s*(implementation|api|compileOnly|runtimeOnly|testImplementation|"
            r"testRuntimeOnly|kapt|ksp)\s*(?:\(\s*)?[\"']([^\"':\s]+:[^\"':\s]+"
            r"(?::[^\"'\s]+)?)[\"']",
        )
        for line in text.splitlines():
            m = grad_re.match(line)
            if not m:
                continue
            conf, coord = m.group(1), m.group(2)
            parts = coord.split(":")
            name = f"{parts[0]}:{parts[1]}"
            ver = parts[2] if len(parts) > 2 else None
            scope = "test" if conf.startswith("test") else "runtime"
            deps.append(
                DependencyEntry(
                    name=name,
                    version=ver,
                    ecosystem="java",
                    package_manager="gradle",
                    scope=scope,
                    source=rel_path,
                )
            )

    def _parse_composer_json(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
        warnings: list[str],
    ) -> None:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            warnings.append(f"Malformed JSON in '{rel_path}': {exc.msg}")
            return
        if not isinstance(data, dict):
            return
        if "require" in data or "require-dev" in data:
            package_managers.add("composer")
        for field_name, scope in (("require", "runtime"), ("require-dev", "dev")):
            sec = data.get(field_name)
            if isinstance(sec, dict):
                for name, ver in sorted(sec.items()):
                    if name == "php" or name.startswith("ext-"):
                        continue
                    deps.append(
                        DependencyEntry(
                            name=name,
                            version=str(ver) if ver is not None else None,
                            ecosystem="php",
                            package_manager="composer",
                            scope=scope,
                            source=rel_path,
                        )
                    )

    def _parse_gemfile(
        self,
        rel_path: str,
        text: str,
        deps: list[DependencyEntry],
        package_managers: set[str],
    ) -> None:
        package_managers.add("bundler")
        gem_re = re.compile(r"^\s*gem\s+[\"']([^\"']+)[\"'](?:\s*,\s*[\"']([^\"']+)[\"'])?")
        for line in text.splitlines():
            m = gem_re.match(line)
            if m:
                deps.append(
                    DependencyEntry(
                        name=m.group(1),
                        version=m.group(2),
                        ecosystem="ruby",
                        package_manager="bundler",
                        scope="runtime",
                        source=rel_path,
                    )
                )

    def _detect_compose_databases(
        self,
        rel_path: str,
        text: str,
        databases: _EvidenceAccumulator,
    ) -> None:
        image_re = re.compile(r"^\s*image\s*:\s*[\"']?([^\s#\"']+)", re.IGNORECASE)
        for line in text.splitlines():
            m = image_re.match(line)
            if not m:
                continue
            image_val = m.group(1).lower()
            image_repo = image_val.split(":", 1)[0].split("@", 1)[0]
            repo_leaf = image_repo.rsplit("/", 1)[-1]
            if repo_leaf.endswith(_COMPOSE_NON_DB_SUFFIXES):
                continue
            db_name = _COMPOSE_DB_IMAGE_EXACT.get(repo_leaf)
            if db_name is None:
                # Handle official versioned variants such as postgres-alpine without catching tools
                for marker, candidate_db in _COMPOSE_DB_IMAGE_EXACT.items():
                    if repo_leaf.startswith(f"{marker}-") and any(
                        tok in repo_leaf for tok in ("alpine", "bookworm", "bullseye", "debian")
                    ):
                        db_name = candidate_db
                        break
            if db_name is not None:
                databases.add(
                    db_name,
                    "database",
                    rel_path,
                    f"docker-compose image '{image_val}'",
                )

    def _extract_readme_summary(
        self,
        repository: Path,
        doc_files: list[ParsedFileInfo],
        warnings: list[str],
    ) -> ReadmeSummary:
        if not doc_files:
            return ReadmeSummary()

        def _readme_rank(item: ParsedFileInfo) -> tuple[int, int, str]:
            name_low = item.path.name.lower()
            is_readme = 0 if name_low.startswith("readme.") else 1
            depth = item.relative_path.count("/")
            return (is_readme, depth, item.relative_path)

        best = min(doc_files, key=_readme_rank)
        if not best.path.name.lower().startswith("readme."):
            return ReadmeSummary(path=best.relative_path)

        text = self._safe_read_text(best.path, best.relative_path, warnings)
        if not text:
            return ReadmeSummary(path=best.relative_path)

        lines = text.splitlines()
        title: str | None = None
        headings: list[str] = []
        para_lines: list[str] = []
        in_fence = False
        in_frontmatter = False
        found_summary = False

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if idx == 1 and stripped == "---":
                in_frontmatter = True
                continue
            if in_frontmatter:
                if stripped in {"---", "..."}:
                    in_frontmatter = False
                continue
            if stripped.startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            hm = re.match(r"^(#{1,3})\s+(.+?)\s*#*\s*$", stripped)
            if hm:
                level, heading_text = len(hm.group(1)), hm.group(2).strip()
                if title is None and level == 1:
                    title = heading_text
                elif len(headings) < 15:
                    headings.append(heading_text)
                if para_lines:
                    found_summary = True
                continue

            if found_summary:
                continue

            if not stripped:
                if para_lines:
                    found_summary = True
                continue

            # Skip Markdown images / HTML badges
            if stripped.startswith(
                ("<a ", "<a\t", "![", "[![", "<p", "<img", "<div", "</", "<!--")
            ):
                continue
            para_lines.append(stripped)

        summary_text: str | None = None
        if para_lines:
            joined = " ".join(para_lines)
            summary_text = joined[:397].rstrip() + "..." if len(joined) > 400 else joined

        return ReadmeSummary(
            path=best.relative_path,
            title=title,
            headings=headings,
            summary=summary_text,
        )

    def _detect_entry_points(
        self,
        repository: Path,
        files: list[ParsedFileInfo],
        js_entry_candidates: list[tuple[str, str, str]],
        chunks: list[dict] | None,
        warnings: list[str],
        *,
        deps: list[DependencyEntry] | None = None,
        has_nextjs: bool = False,
    ) -> list[EntryPointInfo]:
        file_map = {f.relative_path: f for f in files}
        found: dict[str, EntryPointInfo] = {}
        has_django_dep = any(
            d.ecosystem == "python" and _normalize_py_name(d.name) == "django" for d in (deps or [])
        )

        def _add(path: str, kind: str, reason: str, symbol: str | None = None) -> None:
            if path not in found:
                found[path] = EntryPointInfo(
                    path=path,
                    kind=kind,
                    reason=reason,
                    symbol=symbol,
                )

        # 1. Explicit package.json targets (only if file actually exists in repo)
        for candidate_path, kind, reason in js_entry_candidates:
            if candidate_path in file_map:
                _add(candidate_path, kind, reason)

        fastapi_re = re.compile(
            r"^[ \t]*(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*|return\s+)(?:fastapi\.)?FastAPI\s*\(",
            re.MULTILINE,
        )
        flask_re = re.compile(
            r"^[ \t]*(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*|return\s+)(?:flask\.)?Flask\s*\(",
            re.MULTILINE,
        )

        # 2. Chunk-derived entrypoint hints (from Phase 2B.2 AST/symbol extraction!)
        if chunks:
            for chunk in chunks:
                rel = chunk.get("file_path") or ""
                sym = chunk.get("symbol_name")
                content = chunk.get("content") or ""
                if rel not in file_map or _is_test_path(rel):
                    continue
                if sym == "__main__":
                    _add(rel, "python_main", "Contains __main__ entrypoint guard", "__main__")
                elif chunk.get("language") == "python":
                    if fastapi_re.search(content):
                        _add(rel, "api_server", "Instantiates FastAPI application")
                    elif flask_re.search(content) and "APIRouter(" not in content:
                        _add(rel, "api_server", "Instantiates Flask application")

        # 3. Deterministic path & filename heuristics
        for finfo in sorted(files, key=lambda item: item.relative_path):
            rel = finfo.relative_path
            if _is_test_path(rel):
                continue
            lower_rel = rel.lower()
            lower_name = finfo.path.name.lower()
            depth = rel.count("/")

            if lower_name in _STATIC_ENTRY_FILENAMES and depth <= 3:
                kind, reason = _STATIC_ENTRY_FILENAMES[lower_name]
                if finfo.extension == ".py" and rel not in found:
                    snippet = self._safe_read_text(finfo.path, rel, warnings) or ""
                    if lower_name == "manage.py":
                        has_django_code = (
                            has_django_dep
                            or "django" in snippet.lower()
                            or "DJANGO_SETTINGS_MODULE" in snippet
                        )
                        if not has_django_code:
                            kind = "cli_or_runner"
                            reason = "Python management script"
                    elif fastapi_re.search(snippet):
                        reason = "FastAPI application entry point"
                        kind = "api_server"
                    elif flask_re.search(snippet):
                        reason = "Flask application entry point"
                        kind = "api_server"
                    elif (
                        'if __name__ == "__main__"' in snippet
                        or "if __name__ == '__main__'" in snippet
                    ):
                        reason = "Python executable entry point"
                _add(rel, kind, reason)
                continue

            if lower_rel in {
                "app/layout.tsx",
                "app/layout.jsx",
                "src/app/layout.tsx",
                "src/app/layout.jsx",
                "app/page.tsx",
                "app/page.jsx",
                "src/app/page.tsx",
                "src/app/page.jsx",
                "pages/_app.tsx",
                "pages/_app.jsx",
                "index.ts",
                "index.js",
                "src/index.ts",
                "src/index.js",
                "server.ts",
                "server.js",
                "src/server.ts",
                "src/server.js",
                "public/index.php",
            }:
                is_web_root = "layout" in lower_name or "page" in lower_name
                kind = "web_entrypoint" if is_web_root else "application_entry"
                if is_web_root and has_nextjs:
                    reason = f"Next.js root entry-point file '{finfo.path.name}'"
                else:
                    reason = f"Standard entry-point file '{finfo.path.name}'"
                _add(rel, kind, reason)
                continue

            if re.match(r"^(?:.*[/])?cmd/[^/]+/main\.go$", lower_rel):
                _add(rel, "cli_or_server", "Go command binary entry point")
            elif re.match(r"^(?:.*[/])?[A-Za-z0-9_]+Application\.(?:java|kt)$", rel):
                _add(rel, "application_entry", "JVM application bootstrap class")

        return [found[k] for k in sorted(found.keys())][:25]

    def _classify_technologies(
        self,
        files: list[ParsedFileInfo],
        deps: list[DependencyEntry],
        warnings: list[str],
        *,
        malformed_manifests: set[str] | None = None,
    ) -> tuple[list[DetectedTechnology], list[DetectedTechnology], list[DetectedTechnology]]:
        frameworks = _EvidenceAccumulator()
        technologies = _EvidenceAccumulator()
        databases = _EvidenceAccumulator()
        malformed = malformed_manifests or set()

        # Dependency-backed detection (strict exact / normalized matching)
        for dep in deps:
            src = dep.source
            if dep.ecosystem == "python":
                norm = _normalize_py_name(dep.name)
                if norm in _PYTHON_FRAMEWORK_PACKAGES:
                    cname, ctype = _PYTHON_FRAMEWORK_PACKAGES[norm]
                    frameworks.add(cname, ctype, src, f"Python dependency '{dep.name}'")
                if norm in _PYTHON_TECH_PACKAGES:
                    cname, ctype = _PYTHON_TECH_PACKAGES[norm]
                    technologies.add(cname, ctype, src, f"Python dependency '{dep.name}'")
                if norm in _PYTHON_DB_PACKAGES:
                    db_name = _PYTHON_DB_PACKAGES[norm]
                    databases.add(db_name, "database", src, f"Python driver/client '{dep.name}'")

            elif dep.ecosystem == "javascript":
                pkg_low = dep.name.lower()
                if pkg_low in _JS_FRAMEWORK_PACKAGES:
                    cname, ctype = _JS_FRAMEWORK_PACKAGES[pkg_low]
                    frameworks.add(cname, ctype, src, f"npm dependency '{dep.name}'")
                if pkg_low in _JS_TECH_PACKAGES:
                    cname, ctype = _JS_TECH_PACKAGES[pkg_low]
                    technologies.add(cname, ctype, src, f"npm dependency '{dep.name}'")
                if pkg_low in _JS_DB_PACKAGES:
                    db_name = _JS_DB_PACKAGES[pkg_low]
                    databases.add(db_name, "database", src, f"npm driver/client '{dep.name}'")

            elif dep.ecosystem == "go":
                for prefix, cname, ctype in _GO_FRAMEWORK_PREFIXES:
                    if dep.name == prefix or dep.name.startswith(f"{prefix}/"):
                        frameworks.add(cname, ctype, src, f"Go module '{dep.name}'")
                for prefix, db_name in _GO_DB_PREFIXES:
                    if dep.name == prefix or dep.name.startswith(f"{prefix}/"):
                        databases.add(db_name, "database", src, f"Go driver '{dep.name}'")

            elif dep.ecosystem == "rust":
                crate_low = dep.name.lower()
                if crate_low in _RUST_FRAMEWORK_PACKAGES:
                    cname, ctype = _RUST_FRAMEWORK_PACKAGES[crate_low]
                    frameworks.add(cname, ctype, src, f"Cargo dependency '{dep.name}'")

            elif dep.ecosystem == "java":
                coord_low = dep.name.lower()
                java_fw = _match_java_framework(coord_low)
                if java_fw is not None:
                    cname, ctype = java_fw
                    frameworks.add(cname, ctype, src, f"JVM dependency '{dep.name}'")
                java_db = _match_java_database(coord_low)
                if java_db is not None:
                    databases.add(java_db, "database", src, f"JVM driver '{dep.name}'")

            elif dep.ecosystem == "php":
                if dep.name == "laravel/framework":
                    frameworks.add(
                        "Laravel",
                        "backend_framework",
                        src,
                        "Composer 'laravel/framework'",
                    )
                elif dep.name == "symfony/framework-bundle":
                    frameworks.add(
                        "Symfony",
                        "backend_framework",
                        src,
                        "Composer 'symfony/framework-bundle'",
                    )

            elif dep.ecosystem == "ruby":
                if dep.name == "rails":
                    frameworks.add("Ruby on Rails", "backend_framework", src, "Gemfile 'rails'")
                elif dep.name == "sinatra":
                    frameworks.add("Sinatra", "backend_framework", src, "Gemfile 'sinatra'")

        # File- and infrastructure-backed detection (ignore test fixtures under test dirs)
        sql_files: list[str] = []
        ts_files: list[str] = []
        dockerfiles: list[str] = []
        compose_files: list[str] = []
        gh_workflows: list[str] = []

        for finfo in files:
            rel = finfo.relative_path
            if _is_test_path(rel):
                continue
            lower_name = finfo.path.name.lower()

            if (
                lower_name == "dockerfile"
                or lower_name.startswith("dockerfile.")
                or finfo.extension == ".dockerfile"
            ):
                dockerfiles.append(rel)
            elif lower_name in {
                "docker-compose.yml",
                "docker-compose.yaml",
                "compose.yml",
                "compose.yaml",
            }:
                compose_files.append(rel)
                text = self._safe_read_text(finfo.path, rel, warnings)
                if text:
                    self._detect_compose_databases(rel, text, databases)
            elif rel.lower().startswith(".github/workflows/") and finfo.extension in {
                ".yml",
                ".yaml",
            }:
                gh_workflows.append(rel)
            elif lower_name == "package.json":
                if rel not in malformed:
                    technologies.add("Node.js", "runtime", rel, "package.json manifest")
            elif lower_name == "tsconfig.json":
                technologies.add(
                    "TypeScript",
                    "language_tooling",
                    rel,
                    "tsconfig.json configuration",
                )
            elif lower_name == "alembic.ini":
                frameworks.add("Alembic", "database_migration", rel, "alembic.ini configuration")
            elif lower_name.startswith("next.config."):
                frameworks.add("Next.js", "fullstack_framework", rel, f"Next.js config '{rel}'")
            elif lower_name.startswith("tailwind.config."):
                frameworks.add("Tailwind CSS", "css_framework", rel, f"Tailwind config '{rel}'")

            if finfo.extension == ".sql":
                sql_files.append(rel)
            elif finfo.extension in {".ts", ".tsx", ".mts", ".cts"}:
                ts_files.append(rel)

        for rel in dockerfiles[:5]:
            technologies.add("Docker", "containerization", rel, f"Dockerfile '{rel}'")
        for rel in compose_files[:5]:
            technologies.add(
                "Docker Compose",
                "container_orchestration",
                rel,
                f"Compose file '{rel}'",
            )
        for rel in gh_workflows[:5]:
            technologies.add("GitHub Actions", "ci_cd", rel, f"Workflow file '{rel}'")
        if sql_files:
            databases.add(
                "SQL",
                "database_language",
                sql_files[0],
                f"{len(sql_files)} SQL file(s)",
            )
        if ts_files:
            technologies.add(
                "TypeScript",
                "language_tooling",
                ts_files[0],
                f"{len(ts_files)} TypeScript file(s)",
            )

        return (
            frameworks.to_sorted_list(),
            technologies.to_sorted_list(),
            databases.to_sorted_list(),
        )

    def generate_profile(
        self,
        repository_path: str,
        repository_id: str | None = None,
        *,
        discovery: FileDiscoveryResult | None = None,
        chunks: list[dict] | None = None,
    ) -> RepositoryProfile:
        repository = Path(repository_path).resolve()
        repo_name = repository.name
        resolved_repo_id = repository_id or repo_name

        file_discovery = (
            discovery if discovery is not None else self.parser.discover_files(str(repository))
        )
        files = sorted(file_discovery.files, key=lambda item: item.relative_path)
        warnings: list[str] = []

        # Language statistics (programming source_code files only)
        lang_counts: dict[str, dict] = {}
        by_category: dict[str, int] = {}
        by_extension: dict[str, int] = {}
        config_files: list[str] = []
        infra_files: list[str] = []
        db_files: list[str] = []
        doc_infos: list[ParsedFileInfo] = []
        total_size_bytes = 0

        for finfo in files:
            total_size_bytes += finfo.size_bytes
            by_category[finfo.category] = by_category.get(finfo.category, 0) + 1
            ext_key = finfo.extension or "(no_ext)"
            by_extension[ext_key] = by_extension.get(ext_key, 0) + 1

            if finfo.category == "source_code":
                lang = detect_language(finfo.path)
                entry = lang_counts.setdefault(
                    lang,
                    {
                        "file_count": 0,
                        "total_size_bytes": 0,
                        "extensions": set(),
                        "sample_files": [],
                    },
                )
                entry["file_count"] += 1
                entry["total_size_bytes"] += finfo.size_bytes
                if finfo.extension:
                    entry["extensions"].add(finfo.extension)
                if len(entry["sample_files"]) < 5:
                    entry["sample_files"].append(finfo.relative_path)
            elif finfo.category == "configuration":
                config_files.append(finfo.relative_path)
            elif finfo.category == "infrastructure":
                infra_files.append(finfo.relative_path)
            elif finfo.category == "database":
                db_files.append(finfo.relative_path)
            elif finfo.category == "documentation":
                doc_infos.append(finfo)

        languages = [
            LanguageSummary(
                name=lang_name,
                file_count=stats["file_count"],
                total_size_bytes=stats["total_size_bytes"],
                extensions=sorted(stats["extensions"]),
                sample_files=stats["sample_files"],
            )
            for lang_name, stats in sorted(
                lang_counts.items(),
                key=lambda item: (-item[1]["file_count"], item[0]),
            )
        ]

        # Dependency extraction across discovered manifests + extra non-ignored manifests
        deps: list[DependencyEntry] = []
        package_managers: set[str] = set()
        js_entry_candidates: list[tuple[str, str, str]] = []
        malformed_manifests: set[str] = set()

        manifest_targets: list[tuple[str, Path]] = [
            (f.relative_path, f.path)
            for f in files
            if f.category in {"configuration", "infrastructure"}
            and not _is_test_path(f.relative_path)
        ]
        extra_manifests = self._discover_extra_manifests(repository, files)
        for rel_extra, path_extra in sorted(extra_manifests.items()):
            if _is_test_path(rel_extra):
                continue
            manifest_targets.append((rel_extra, path_extra))
            if rel_extra not in config_files:
                config_files.append(rel_extra)

        for rel_path, full_path in sorted(manifest_targets, key=lambda item: item[0]):
            fname_low = full_path.name.lower()
            if fname_low == "package.json":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_package_json(
                        rel_path,
                        text,
                        deps,
                        package_managers,
                        warnings,
                        js_entry_candidates,
                        malformed_manifests=malformed_manifests,
                    )
            elif fname_low == "requirements.txt" or (
                fname_low.startswith(("requirements-", "requirements_"))
                and fname_low.endswith(".txt")
            ):
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_requirements_txt(rel_path, text, deps, package_managers)
            elif fname_low == "pyproject.toml":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_pyproject_toml(rel_path, text, deps, package_managers, warnings)
            elif fname_low == "go.mod":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_go_mod(rel_path, text, deps, package_managers)
            elif fname_low == "cargo.toml":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_cargo_toml(rel_path, text, deps, package_managers, warnings)
            elif fname_low == "pom.xml":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_pom_xml(rel_path, text, deps, package_managers, warnings)
            elif fname_low in {"build.gradle", "build.gradle.kts"}:
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_gradle(rel_path, text, deps, package_managers)
            elif fname_low == "composer.json":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_composer_json(rel_path, text, deps, package_managers, warnings)
            elif fname_low == "gemfile":
                text = self._safe_read_text(full_path, rel_path, warnings)
                if text is not None:
                    self._parse_gemfile(rel_path, text, deps, package_managers)
            elif fname_low == "pnpm-workspace.yaml":
                package_managers.add("pnpm")

        # Deduplicate dependencies deterministically
        seen_deps: set[tuple[str, str, str, str]] = set()
        unique_deps: list[DependencyEntry] = []
        for dep in sorted(
            deps,
            key=lambda d: (d.source, d.scope, d.name.lower()),
        ):
            key = (dep.source, dep.scope, dep.name.lower(), dep.package_manager)
            if key not in seen_deps:
                seen_deps.add(key)
                unique_deps.append(dep)

        frameworks, technologies, databases = self._classify_technologies(
            files,
            unique_deps,
            warnings,
            malformed_manifests=malformed_manifests,
        )
        has_nextjs = any(fw.name.lower() == "next.js" for fw in frameworks)
        directory_tree = self._build_directory_tree(files)
        entry_points = self._detect_entry_points(
            repository,
            files,
            js_entry_candidates,
            chunks,
            warnings,
            deps=unique_deps,
            has_nextjs=has_nextjs,
        )
        readme_summary = self._extract_readme_summary(repository, doc_infos, warnings)

        file_stats = FileStatistics(
            total_files=len(files),
            total_size_bytes=total_size_bytes,
            skipped_files=file_discovery.skipped_count,
            skipped_reasons=dict(sorted(file_discovery.skipped_reasons.items())),
            by_category=dict(sorted(by_category.items())),
            by_extension=dict(sorted(by_extension.items())),
        )

        return RepositoryProfile(
            repository_id=resolved_repo_id,
            repository_name=repo_name,
            languages=languages,
            frameworks=frameworks,
            technologies=technologies,
            databases=databases,
            dependencies=unique_deps,
            package_managers=sorted(package_managers),
            directory_tree=directory_tree,
            file_statistics=file_stats,
            entry_points=entry_points,
            configuration_files=sorted(config_files),
            infrastructure_files=sorted(infra_files),
            database_files=sorted(db_files),
            documentation_files=sorted(doc.relative_path for doc in doc_infos),
            readme=readme_summary,
            warnings=warnings,
        )
