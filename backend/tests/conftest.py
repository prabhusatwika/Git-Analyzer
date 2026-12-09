import os
import shutil
import socket
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Give every pytest process a storage root outside the application tree.  The
# service constructors below are patched before test modules import API routers
# (which create module-level service instances).
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
TEST_STORAGE_ROOT = Path(tempfile.mkdtemp(prefix="git-analyzer-pytest-")).resolve()
os.environ["GIT_ANALYZER_TEST_STORAGE_ROOT"] = str(TEST_STORAGE_ROOT)
_ALLOWED_TEST_ROOTS = (TEST_STORAGE_ROOT,)
_APPLICATION_STORAGE_ROOTS = (
    Path(__file__).resolve().parents[1] / "storage",
    Path(__file__).resolve().parents[2] / "storage",
)


def _is_within_test_root(path) -> bool:
    try:
        decoded = os.fsdecode(path)
        normalized = decoded.replace("/", "\\").lower()
        # Windows null-device handles are not filesystem storage destinations.
        if normalized in {"nul", "\\\\.\\nul", os.devnull.lower()}:
            return True
        candidate = Path(decoded).resolve()
        return any(
            candidate == root or candidate.is_relative_to(root) for root in _ALLOWED_TEST_ROOTS
        )
    except (TypeError, ValueError, OSError):
        return False


def _is_application_storage_path(path) -> bool:
    try:
        candidate = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        return any(
            os.path.commonpath((candidate, os.path.normcase(str(root))))
            == os.path.normcase(str(root))
            for root in _APPLICATION_STORAGE_ROOTS
        )
    except (TypeError, ValueError, OSError):
        return False


def _storage_write_guard(event, args):
    """Reject Python filesystem mutations outside this pytest process's temp root."""
    paths = ()
    if event == "open" and args:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = (isinstance(mode, str) and any(flag in mode for flag in "wax+")) or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            )
            if writing:
                paths = (path,)
            elif _is_application_storage_path(path):
                raise PermissionError(
                    f"Test storage isolation blocked a read from application storage: {path!r}"
                )
    elif event == "sqlite3.connect" and args and args[0] != ":memory:":
        if not _is_within_test_root(args[0]):
            raise PermissionError(f"Test SQLite path is outside the isolated root: {args[0]!r}")
    elif event in {
        "os.mkdir",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.chmod",
        "os.chown",
        "os.truncate",
        "os.utime",
    }:
        paths = args[:1]
    elif event in {"os.rename", "os.replace"}:
        paths = args[:2]
    elif event in {"os.symlink", "os.link", "shutil.copyfile", "shutil.copystat"}:
        paths = args[:2]
    elif event in {"os.listdir", "os.scandir"} and args:
        if _is_application_storage_path(args[0]):
            raise PermissionError(
                f"Test storage isolation blocked listing application storage: {args[0]!r}"
            )

    for path in paths:
        if not _is_within_test_root(path):
            raise PermissionError(
                f"Test storage isolation blocked a write outside {TEST_STORAGE_ROOT}: {path!r}"
            )


def pytest_configure(config):
    # pytest's tmp_path fixture then also lives under the same guarded root.
    config.option.basetemp = str(TEST_STORAGE_ROOT / "pytest-tmp")


def _install_storage_path_isolation():
    """Redirect storage defaults while preserving production class defaults."""
    import chromadb

    from app.services.indexing.repo_profile_service import RepositoryProfileService
    from app.services.repository.clone_service import CloneService
    from app.services.repository.current_repository_service import CurrentRepositoryService
    from app.services.search.bm25_service import BM25IndexService
    from app.services.vectorstore.chroma_service import ChromaService

    # GitPython needs a concrete executable path in some Windows test hosts.
    # Resolve it from PATH without invoking Git; repository lifecycle tests
    # still use their existing mocks and isolated clone destinations.
    git_executable = shutil.which("git")
    if git_executable:
        os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", git_executable)

    current_init = CurrentRepositoryService.__init__
    def isolated_current_init(self, *args, **kwargs):
        if current_init is not object.__init__:
            current_init(self, *args, **kwargs)
        configured_file = Path(type(self).FILE)
        self.FILE = (
            configured_file
            if _is_within_test_root(configured_file)
            else TEST_STORAGE_ROOT / "current_repository.json"
        )
    CurrentRepositoryService.__init__ = isolated_current_init

    clone_init = CloneService.__init__
    def isolated_clone_init(self, *args, **kwargs):
        if clone_init is not object.__init__:
            clone_init(self, *args, **kwargs)
        configured_directory = Path(type(self).STORAGE_DIRECTORY)
        self.STORAGE_DIRECTORY = (
            configured_directory
            if _is_within_test_root(configured_directory)
            else TEST_STORAGE_ROOT / "repositories"
        )
    CloneService.__init__ = isolated_clone_init

    bm25_init = BM25IndexService.__init__
    def isolated_bm25_init(self, storage_dir=None, *args, **kwargs):
        target = TEST_STORAGE_ROOT / "bm25" if storage_dir is None else Path(storage_dir)
        if not _is_within_test_root(target):
            raise PermissionError(f"BM25 test path is outside the isolated root: {target}")
        bm25_init(self, target, *args, **kwargs)
        self._test_storage_path = target.resolve()
    BM25IndexService.__init__ = isolated_bm25_init

    profile_init = RepositoryProfileService.__init__
    def isolated_profile_init(self, storage_dir=None, *args, **kwargs):
        from app.core.config import settings

        if storage_dir is None:
            configured = Path(settings.PROFILE_STORAGE_DIR)
            target = (
                configured
                if _is_within_test_root(configured)
                else TEST_STORAGE_ROOT / "profiles"
            )
        else:
            target = Path(storage_dir)
        if not _is_within_test_root(target):
            raise PermissionError(f"Profile test path is outside the isolated root: {target}")
        profile_init(self, target, *args, **kwargs)
        self._test_storage_path = target.resolve()
    RepositoryProfileService.__init__ = isolated_profile_init

    persistent_client = chromadb.PersistentClient

    def isolated_persistent_client(path="./chroma", *args, **kwargs):
        target = TEST_STORAGE_ROOT / "chroma" if str(path) in {"./chroma", "chroma"} else Path(path)
        if not _is_within_test_root(target):
            raise PermissionError(f"ChromaDB test path is outside the isolated root: {target}")
        return persistent_client(path=str(target), *args, **kwargs)

    chromadb.PersistentClient = isolated_persistent_client

    chroma_init = ChromaService.__init__
    def isolated_chroma_init(self, path="storage/chroma", *args, **kwargs):
        if kwargs.get("client") is not None:
            self._test_storage_path = None
            return chroma_init(self, path, *args, **kwargs)
        target = TEST_STORAGE_ROOT / "chroma" if str(path) == "storage/chroma" else Path(path)
        if not _is_within_test_root(target):
            raise PermissionError(f"ChromaDB test path is outside the isolated root: {target}")
        chroma_init(self, target, *args, **kwargs)
        self._test_storage_path = target.resolve()
    ChromaService.__init__ = isolated_chroma_init


_install_storage_path_isolation()
sys.addaudithook(_storage_write_guard)

# 1. Guarantee complete database and secret isolation before any application module loads
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")
os.environ["ENVIRONMENT"] = "testing"
os.environ["INTERNAL_API_SECRET"] = "test-only-internal-service-secret-for-suite"
os.environ["USER_IDENTITY_ASSERTION_SECRET"] = "test-only-user-identity-secret-for-suite"
os.environ["ALLOW_UNVERIFIED_IDENTITY_IN_DEVELOPMENT"] = "true"

# 2. Scoped loopback probe & automatic TestClient lifespan cleanup
_LOOPBACK_CHECKED = False
_LOOPBACK_AVAILABLE = True
_ACTIVE_TEST_CLIENTS: list[TestClient] = []


def _probe_loopback_socket(timeout: float = 0.5) -> bool:
    """
    Checks if loopback TCP socket connections work on the host OS.
    In Windows sandboxed/restricted environments without loopback network privileges,
    socket.socketpair() hangs indefinitely inside accept().
    This probe tests connectivity with an explicit timeout to fail fast.
    """
    try:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.settimeout(timeout)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(timeout)
        client.connect(("127.0.0.1", port))
        conn, _ = server.accept()
        conn.close()
        client.close()
        server.close()
        return True
    except Exception:
        return False


def _check_loopback_for_testclient():
    global _LOOPBACK_CHECKED, _LOOPBACK_AVAILABLE
    if not _LOOPBACK_CHECKED:
        _LOOPBACK_AVAILABLE = _probe_loopback_socket(timeout=0.5)
        _LOOPBACK_CHECKED = True
    if os.name == "nt" and not _LOOPBACK_AVAILABLE:
        pytest.fail(
            "\n[ABORTED] Windows loopback socket restriction detected: "
            "socket.socketpair() cannot establish local TCP connections in this restricted "
            "environment.\n"
            "Starlette/AnyIO TestClient requires loopback networking on Windows.\n"
            "To resolve: permit loopback networking (run pytest outside the sandbox or "
            "with network permissions enabled).\n"
        )


# Hook TestClient.__init__ to:
# a) Check loopback lazily ONLY when a test actually instantiates TestClient
# b) Track active instances for guaranteed lifespan cleanup
_orig_testclient_init = TestClient.__init__


def _safe_testclient_init(self, *args, **kwargs):
    _check_loopback_for_testclient()
    _orig_testclient_init(self, *args, **kwargs)
    _ACTIVE_TEST_CLIENTS.append(self)


TestClient.__init__ = _safe_testclient_init


@pytest.fixture(autouse=True)
def cleanup_active_test_clients():
    """
    Guarantees that all TestClient instances properly execute lifespan shutdown
    and close their AnyIO background portals on test teardown.
    """
    yield
    while _ACTIVE_TEST_CLIENTS:
        c = _ACTIVE_TEST_CLIENTS.pop()
        try:
            c.close()
        except Exception:
            pass


@pytest.fixture(autouse=True)
def restore_storage_service_defaults():
    """Restore service path attributes after tests that mutate shared instances."""
    from app.api.v1 import repositories as repository_api

    current_repository_service = repository_api.current_repository_service
    clone_service = repository_api.clone_service
    indexing_service = repository_api.indexing_service
    chroma_service = indexing_service.chroma_service
    profile_service = indexing_service.profile_service
    bm25_service = indexing_service.bm25_service

    yield
    # API routers keep shared service instances; restore the isolated instances
    # and paths even if a test changed a module global or instance attribute.
    repository_api.current_repository_service = current_repository_service
    repository_api.clone_service = clone_service
    repository_api.indexing_service = indexing_service
    current_repository_service.FILE = TEST_STORAGE_ROOT / "current_repository.json"
    clone_service.STORAGE_DIRECTORY = TEST_STORAGE_ROOT / "repositories"
    indexing_service.chroma_service = chroma_service
    indexing_service.profile_service = profile_service
    indexing_service.bm25_service = bm25_service


@pytest.fixture(autouse=True)
def prevent_external_database_connections(monkeypatch):
    """
    Prevents FastAPI lifespan from connecting to external/production PostgreSQL
    during test runs, ensuring complete test isolation.
    """
    monkeypatch.setattr("app.main.init_db", lambda: None)


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """
    Yields a clean TestClient instance and safely tears it down.
    """
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
