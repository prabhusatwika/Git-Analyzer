from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.indexing.indexing_coordinator import IndexingCoordinator
from app.services.repository.clone_service import CloneService


def test_same_basename_uses_distinct_stable_directories():
    service = CloneService()

    alice = service.get_repository_directory("api", storage_identity=41001)
    bob = service.get_repository_directory("api", storage_identity=41002)

    assert alice != bob
    assert alice == service.get_repository_directory("api", storage_identity=41001)
    assert alice == service.get_repository_directory("renamed-api", storage_identity=41001)


def _fake_git_repo(remote_url: str):
    return SimpleNamespace(remotes=[SimpleNamespace(name="origin", url=remote_url)])


def test_existing_mismatched_remote_is_rejected_without_recloning(tmp_path, monkeypatch):
    service = CloneService()
    service.STORAGE_DIRECTORY = tmp_path / "repositories"
    clone_url = "https://github.com/alice/api.git"
    destination = service.get_repository_directory("api", storage_identity=41001)
    (destination / ".git").mkdir(parents=True)
    repo_factory = MagicMock(return_value=_fake_git_repo("https://github.com/bob/api.git"))
    repo_factory.clone_from = MagicMock()
    monkeypatch.setattr("app.services.repository.clone_service.Repo", repo_factory)

    with pytest.raises(RuntimeError, match="mismatched or missing Git origin"):
        service.clone_repository(
            clone_url=clone_url,
            repository_name="api",
            storage_identity=41001,
        )

    repo_factory.clone_from.assert_not_called()
    assert (destination / ".git").is_dir()


def test_existing_matching_remote_is_reused(tmp_path, monkeypatch):
    service = CloneService()
    service.STORAGE_DIRECTORY = tmp_path / "repositories"
    clone_url = "https://github.com/alice/api.git"
    destination = service.get_repository_directory("api", storage_identity=41001)
    (destination / ".git").mkdir(parents=True)
    repo_factory = MagicMock(return_value=_fake_git_repo("https://github.com/alice/api"))
    repo_factory.clone_from = MagicMock()
    monkeypatch.setattr("app.services.repository.clone_service.Repo", repo_factory)

    result = service.clone_repository(
        clone_url=clone_url,
        repository_name="api",
        storage_identity=41001,
    )

    assert Path(result) == destination
    repo_factory.clone_from.assert_not_called()


def test_cleanup_removes_only_requested_identity(tmp_path):
    service = CloneService()
    service.STORAGE_DIRECTORY = tmp_path / "repositories"
    target = service.get_repository_directory("api", storage_identity=41001)
    neighbor = service.get_repository_directory("api", storage_identity=41002)
    target.mkdir(parents=True)
    neighbor.mkdir(parents=True)
    (target / "marker.txt").write_text("target", encoding="utf-8")
    (neighbor / "marker.txt").write_text("neighbor", encoding="utf-8")

    service.delete_repository("api", storage_identity=41001)

    assert not target.exists()
    assert (neighbor / "marker.txt").read_text(encoding="utf-8") == "neighbor"


def test_concurrent_same_basename_clones_use_separate_destinations(tmp_path):
    service = CloneService()
    service.STORAGE_DIRECTORY = tmp_path / "repositories"
    rendezvous = Barrier(2)

    def fake_execute(*, url, to_path, env, timeout):
        rendezvous.wait(timeout=3)
        Path(to_path).mkdir(parents=True, exist_ok=True)
        (Path(to_path) / "remote.txt").write_text(url, encoding="utf-8")

    service._execute_clone_with_timeout = fake_execute
    repositories = (
        ("https://github.com/alice/api.git", 41001),
        ("https://github.com/bob/api.git", 41002),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda item: service.clone_repository(
                    clone_url=item[0],
                    repository_name="api",
                    storage_identity=item[1],
                ),
                repositories,
            )
        )

    assert results[0] != results[1]
    assert Path(results[0], "remote.txt").read_text(encoding="utf-8") == repositories[0][0]
    assert Path(results[1], "remote.txt").read_text(encoding="utf-8") == repositories[1][0]


def test_indexing_keeps_canonical_identity_and_clone_storage_identity_separate(monkeypatch):
    canonical = "alice/api"
    chunk = {
        "id": "chunk-1",
        "content": "def handler(): pass",
        "repository_id": canonical,
        "file_path": "main.py",
        "start_line": 1,
        "chunk_index": 0,
    }
    parser = MagicMock()
    parser.discover_files.return_value = "discovered-files"
    chunk_service = MagicMock()
    chunk_service.parser = parser
    chunk_service.create_chunks.return_value = {
        "chunks": [chunk],
        "repository_name": "api",
    }
    embedding_service = MagicMock()
    chroma_service = MagicMock()
    bm25_service = MagicMock()
    profile_service = MagicMock()
    profile_service.generate_and_save_profile.return_value = (MagicMock(), "profile-path")
    indexing_service = SimpleNamespace(
        chunk_service=chunk_service,
        embedding_batch_size=4,
        vector_upsert_batch_size=8,
        embedding_service=embedding_service,
        chroma_service=chroma_service,
        _get_bm25_service=lambda: bm25_service,
        _get_profile_service=lambda: profile_service,
    )
    clone_service = MagicMock()
    clone_service.clone_repository.return_value = "isolated-clone-path"
    persist = MagicMock(return_value=(1, 1, 0))
    monkeypatch.setattr(
        "app.services.indexing.repository_indexing_service.persist_chunks_in_batches",
        persist,
    )
    coordinator = IndexingCoordinator(
        max_concurrent=1,
        clone_service=clone_service,
        indexing_service=indexing_service,
    )

    result = coordinator.run_pipeline(
        db_factory=MagicMock(),
        repo_db_id=None,
        user_id=None,
        github_repo_id=41001,
        clone_url="https://github.com/alice/api.git",
        repository_name="api",
        full_name=canonical,
        run_arch_analysis=False,
    )

    assert result["repository_id"] == canonical
    clone_service.clone_repository.assert_called_once_with(
        clone_url="https://github.com/alice/api.git",
        repository_name="api",
        auth_token=None,
        storage_identity=41001,
    )
    assert chunk_service.create_chunks.call_args.kwargs["repository_id"] == canonical
    assert persist.call_args.kwargs["repository_id"] == canonical
    assert bm25_service.build_index.call_args.kwargs["repository_id"] == canonical
    assert profile_service.generate_and_save_profile.call_args.kwargs["repository_id"] == canonical
