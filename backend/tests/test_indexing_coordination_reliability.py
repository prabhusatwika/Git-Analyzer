import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.indexing.indexing_coordinator import (
    IndexingCoordinator,
    recover_stale_indexing_jobs,
)


@pytest.fixture
def coordinator():
    return IndexingCoordinator(
        max_concurrent=2,
        clone_service=MagicMock(),
        indexing_service=MagicMock(),
    )


def test_docker_backend_remains_single_worker_with_persistent_storage():
    repository_root = Path(__file__).resolve().parents[2]
    dockerfile = (repository_root / "infrastructure/docker/Dockerfile.backend").read_text(
        encoding="utf-8"
    )
    compose = (repository_root / "infrastructure/docker/docker-compose.yml").read_text(
        encoding="utf-8"
    )

    assert '"--workers", "1"' in dockerfile
    assert "backend_storage:/app/storage" in compose


def test_same_github_repository_is_reserved_across_tenants(coordinator):
    alice_id, bob_id = uuid.uuid4(), uuid.uuid4()
    coordinator._register_job(alice_id, 81001)
    try:
        assert coordinator.is_job_active(bob_id, 81001)
        with pytest.raises(ValueError, match="already in progress"):
            coordinator._register_job(bob_id, 81001)
    finally:
        coordinator._unregister_job(alice_id, 81001)


def test_global_concurrency_limit_applies_across_different_repositories(coordinator):
    entered = 0
    max_entered = 0
    guard = threading.Lock()
    release = threading.Event()

    def worker(repo_id: int) -> None:
        nonlocal entered, max_entered
        with coordinator.synchronous_job(uuid.uuid4(), repo_id):
            with guard:
                entered += 1
                max_entered = max(max_entered, entered)
            release.wait(timeout=2)
            with guard:
                entered -= 1

    threads = [threading.Thread(target=worker, args=(repo_id,)) for repo_id in (1, 2, 3)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 1
    while max_entered < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert max_entered == 2
    release.set()
    for thread in threads:
        thread.join(timeout=2)
    assert all(not thread.is_alive() for thread in threads)
    assert max_entered <= 2


def test_failed_synchronous_job_releases_repository_and_concurrency_slot(coordinator):
    repository_id = 81002
    with pytest.raises(RuntimeError, match="simulated failure"):
        with coordinator.synchronous_job(None, repository_id):
            raise RuntimeError("simulated failure")

    assert not coordinator.is_job_active(None, repository_id)
    with coordinator.synchronous_job(None, repository_id):
        assert coordinator.is_job_active(None, repository_id)


def test_pipeline_exception_persists_failure_and_releases_job(coordinator):
    coordinator.clone_service.clone_repository.side_effect = RuntimeError("clone failed")

    with pytest.raises(RuntimeError, match="clone failed"):
        coordinator.run_pipeline(
            db_factory=MagicMock(),
            repo_db_id=None,
            user_id=None,
            github_repo_id=81006,
            clone_url="https://example.test/org/repo.git",
            repository_name="repo",
            full_name="org/repo",
        )

    assert not coordinator.is_job_active(None, 81006)


def test_background_worker_start_failure_releases_reservation(coordinator, monkeypatch):
    class FailedStartThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread start failure")

    monkeypatch.setattr(threading, "Thread", FailedStartThread)
    with pytest.raises(RuntimeError, match="worker could not be started"):
        coordinator.enqueue_pipeline(
            db_factory=MagicMock(),
            repo_db_id=None,
            user_id=None,
            github_repo_id=81003,
            clone_url="https://example.test/org/repo.git",
            repository_name="repo",
            full_name="org/repo",
        )
    assert not coordinator.is_job_active(None, 81003)


def test_shutdown_waits_for_active_worker_to_finish(coordinator):
    started = threading.Event()
    finish = threading.Event()

    def blocking_pipeline(**kwargs):
        started.set()
        finish.wait(timeout=2)

    coordinator.run_pipeline = blocking_pipeline
    coordinator.enqueue_pipeline(
        db_factory=MagicMock(),
        repo_db_id=None,
        user_id=None,
        github_repo_id=81004,
        clone_url="https://example.test/org/repo.git",
        repository_name="repo",
        full_name="org/repo",
    )
    assert started.wait(timeout=1)
    release = threading.Thread(target=lambda: (time.sleep(0.05), finish.set()))
    release.start()
    coordinator.wait_for_shutdown(timeout=1)
    release.join(timeout=1)
    assert not any(thread.is_alive() for thread in coordinator._threads)


def test_recovery_does_not_mark_an_active_repository_failed(coordinator, monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autoflush=False, bind=engine)
    db = session_factory()
    user = User(github_user_id="active-recovery-user", github_username="active")
    db.add(user)
    db.flush()
    repository = ConnectedRepository(
        user_id=user.id,
        github_repo_id=81005,
        name="active-repo",
        full_name="active/active-repo",
        html_url="https://github.com/active/active-repo",
        status="indexing",
        stage="embedding",
        progress_pct=65,
        is_active=True,
    )
    db.add(repository)
    db.commit()
    coordinator._register_job(user.id, repository.github_repo_id)
    monkeypatch.setattr(
        "app.services.indexing.indexing_coordinator.coordinator", coordinator
    )
    try:
        assert recover_stale_indexing_jobs(session_factory) == 0
        db.refresh(repository)
        assert repository.status == "indexing"
        assert repository.stage == "embedding"
    finally:
        coordinator._unregister_job(user.id, repository.github_repo_id)
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
