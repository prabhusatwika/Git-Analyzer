import os
from pathlib import Path

import chromadb
import pytest

from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.repository.clone_service import CloneService
from app.services.repository.current_repository_service import CurrentRepositoryService
from app.services.search.bm25_service import BM25IndexService
from app.services.vectorstore.chroma_service import ChromaService

TEST_STORAGE_ROOT = Path(os.environ["GIT_ANALYZER_TEST_STORAGE_ROOT"]).resolve()


def _inside_test_root(path: Path) -> bool:
    resolved = Path(path).resolve()
    return resolved == TEST_STORAGE_ROOT or resolved.is_relative_to(TEST_STORAGE_ROOT)


def test_repository_lifecycle_storage_defaults_are_isolated():
    current = CurrentRepositoryService()
    clone = CloneService()
    profile = RepositoryProfileService()
    bm25 = BM25IndexService()
    chroma = ChromaService()

    assert _inside_test_root(current.FILE)
    assert _inside_test_root(clone.STORAGE_DIRECTORY)
    assert _inside_test_root(profile.storage_dir)
    assert _inside_test_root(bm25.storage_dir)
    assert _inside_test_root(profile.get_profile_path("owner/repository"))
    assert _inside_test_root(bm25.get_index_path("owner/repository"))
    assert chroma._test_storage_path is not None
    assert _inside_test_root(chroma._test_storage_path)

    from app.api.v1 import repositories as repository_api

    assert _inside_test_root(repository_api.current_repository_service.FILE)
    assert _inside_test_root(repository_api.clone_service.STORAGE_DIRECTORY)
    assert _inside_test_root(repository_api.indexing_service.chroma_service._test_storage_path)
    assert _inside_test_root(repository_api.indexing_service.profile_service.storage_dir)
    assert _inside_test_root(repository_api.indexing_service.bm25_service.storage_dir)


def test_explicit_persistent_service_paths_outside_root_are_rejected(tmp_path):
    outside_root = Path.cwd() / "outside-storage-root"

    with pytest.raises(PermissionError, match="outside the isolated root"):
        BM25IndexService(storage_dir=outside_root)
    with pytest.raises(PermissionError, match="outside the isolated root"):
        RepositoryProfileService(storage_dir=outside_root)
    with pytest.raises(PermissionError, match="outside the isolated root"):
        ChromaService(path=outside_root)
    with pytest.raises(PermissionError, match="outside the isolated root"):
        chromadb.PersistentClient(path=str(outside_root))


def test_filesystem_guard_rejects_writes_outside_the_session_root(tmp_path):
    outside_path = Path.cwd() / "guard-must-not-create-this-file"

    with pytest.raises(PermissionError, match="Test storage isolation blocked"):
        outside_path.open("w", encoding="utf-8")

    assert not outside_path.exists()


def test_filesystem_guard_rejects_reads_from_application_storage():
    application_storage = Path(__file__).resolve().parents[1] / "storage"
    probe_path = application_storage / ".isolated-read-probe-never-created"

    with pytest.raises(PermissionError, match="blocked a read from application storage"):
        probe_path.open("r", encoding="utf-8")
