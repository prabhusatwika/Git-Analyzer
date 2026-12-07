import shutil
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.database import Base
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.indexing.indexing_coordinator import (
    _completed_repository_artifact_issues,
    coordinator,
    recover_stale_indexing_jobs,
)
from app.services.repository.clone_service import CloneService
from app.services.search.bm25_service import BM25IndexService

REPOSITORY_ID = "acme/recovery-repo"
GITHUB_REPOSITORY_ID = 987654


class _Profiles:
    def __init__(self, repository_id: str):
        self.repository_id = repository_id
        self.present = True

    def load_profile(self, _repository_id: str):
        if not self.present:
            return None
        return SimpleNamespace(repository_id=self.repository_id)


class _Chroma:
    def __init__(self):
        self.ids = ["chunk-1"]

    def get_vector_ids(self, *, repository_id: str):
        assert repository_id == REPOSITORY_ID
        return list(self.ids)


@pytest.fixture
def artifact_services(tmp_path):
    clone_root = tmp_path / "repositories"
    clone_service = CloneService()
    clone_service.STORAGE_DIRECTORY = clone_root
    clone = clone_service.get_repository_directory(
        "recovery-repo",
        storage_identity=GITHUB_REPOSITORY_ID,
    )
    (clone / ".git").mkdir(parents=True)
    (clone / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (clone / ".git" / "config").write_text(
        '[core]\n\trepositoryformatversion = 0\n\tbare = false\n'
        '[remote "origin"]\n\turl = https://github.com/acme/recovery-repo.git\n',
        encoding="utf-8",
    )
    (clone / "main.py").write_text("def run(): return True\n", encoding="utf-8")

    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index(
        repository_id=REPOSITORY_ID,
        repository_name="recovery-repo",
        chunks=[
            {
                "id": "chunk-1",
                "content": "def run(): return True",
                "repository_id": REPOSITORY_ID,
                "file_path": "main.py",
                "start_line": 1,
                "chunk_index": 0,
            }
        ],
    )
    profiles = _Profiles(REPOSITORY_ID)
    chroma = _Chroma()
    indexing = SimpleNamespace(
        _get_bm25_service=lambda: bm25,
        _get_profile_service=lambda: profiles,
        chroma_service=chroma,
    )
    repository = SimpleNamespace(
        name="recovery-repo",
        full_name=REPOSITORY_ID,
        github_repo_id=GITHUB_REPOSITORY_ID,
    )
    return SimpleNamespace(
        clone=clone,
        clone_service=clone_service,
        repository=repository,
        indexing=indexing,
        bm25=bm25,
        profiles=profiles,
        chroma=chroma,
    )


def test_compose_mount_covers_backend_persistent_storage_and_postgres_is_separate():
    project_root = Path(__file__).resolve().parents[2]
    compose = (project_root / "infrastructure/docker/docker-compose.yml").read_text(
        encoding="utf-8"
    )
    dockerfile = (project_root / "infrastructure/docker/Dockerfile.backend").read_text(
        encoding="utf-8"
    )

    assert "- backend_storage:/app/storage" in compose
    assert "backend_storage:" in compose
    assert "- postgres_data:/var/lib/postgresql/data" in compose
    assert '"--workers", "1"' in dockerfile
    assert "chown -R app:app storage" in dockerfile


def test_existing_storage_paths_remain_under_the_persisted_storage_directory():
    assert settings.PROFILE_STORAGE_DIR == "storage/profiles"
    assert settings.BM25_STORAGE_DIR == "storage/bm25"

    from app.services.repository.clone_service import CloneService
    from app.services.vectorstore.chroma_service import ChromaService

    assert str(CloneService.STORAGE_DIRECTORY).replace("\\", "/") == "storage/repositories"
    assert signature(ChromaService).parameters["path"].default == "storage/chroma"


def test_bm25_health_check_detects_valid_missing_and_corrupt_indexes(artifact_services):
    bm25 = artifact_services.bm25
    index_path = bm25.get_index_path(REPOSITORY_ID)
    assert bm25.is_index_valid(REPOSITORY_ID) is True

    index_path.unlink()
    assert bm25.is_index_valid(REPOSITORY_ID) is False

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_bytes(b"not a sqlite database")
    assert bm25.is_index_valid(REPOSITORY_ID) is False


def test_empty_chroma_storage_is_not_considered_a_complete_index(artifact_services, tmp_path):
    from app.services.vectorstore.chroma_service import ChromaService

    env = artifact_services
    env.indexing.chroma_service = ChromaService(path=tmp_path / "missing-chroma")

    issues = _completed_repository_artifact_issues(
        env.repository,
        env.clone_service,
        env.indexing,
    )

    assert "ChromaDB vectors" in issues


@pytest.mark.parametrize(
    ("missing_artifact", "expected_issue"),
    [
        ("clone", "repository clone"),
        ("bm25", "BM25 index"),
        ("profile", "repository profile"),
        ("chroma", "ChromaDB vectors"),
    ],
)
def test_completed_repository_artifact_check_reports_missing_data(
    artifact_services, missing_artifact, expected_issue
):
    env = artifact_services
    if missing_artifact == "clone":
        (env.clone / "main.py").unlink()
        shutil.rmtree(env.clone / ".git")
        env.clone.rmdir()
    elif missing_artifact == "bm25":
        env.bm25.get_index_path(REPOSITORY_ID).unlink()
    elif missing_artifact == "profile":
        env.profiles.present = False
    elif missing_artifact == "chroma":
        env.chroma.ids.clear()

    issues = _completed_repository_artifact_issues(
        env.repository,
        env.clone_service,
        env.indexing,
    )

    assert expected_issue in issues


@pytest.fixture
def recovery_database():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = session_factory()
    user = User(github_user_id="recovery-owner", github_username="owner")
    db.add(user)
    db.commit()
    try:
        yield db, session_factory, user
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _completed_repository(user: User) -> ConnectedRepository:
    return ConnectedRepository(
        user_id=user.id,
        github_repo_id=GITHUB_REPOSITORY_ID,
        name="recovery-repo",
        full_name=REPOSITORY_ID,
        html_url="https://github.com/acme/recovery-repo",
        status="ready",
        stage="completed",
        progress_pct=100,
        indexing_completed_at=datetime.now(UTC),
    )


def test_startup_marks_artifact_incomplete_repository_failed_and_observable(
    recovery_database, artifact_services, monkeypatch
):
    db, session_factory, user = recovery_database
    repo = _completed_repository(user)
    db.add(repo)
    db.commit()
    artifact_services.bm25.get_index_path(REPOSITORY_ID).unlink()
    marker = artifact_services.clone / "main.py"

    monkeypatch.setattr(coordinator, "clone_service", artifact_services.clone_service)
    monkeypatch.setattr(coordinator, "indexing_service", artifact_services.indexing)

    recovered = recover_stale_indexing_jobs(session_factory, validate_completed_artifacts=True)

    db.refresh(repo)
    assert recovered == 1
    assert repo.status == "failed"
    assert repo.stage == "failed"
    assert repo.progress_pct == 0
    assert "BM25 index" in repo.error_message
    assert "Reindex this repository" in repo.error_message
    assert marker.read_text(encoding="utf-8") == "def run(): return True\n"


def test_startup_preserves_valid_artifacts_and_does_not_rewrite_ready_state(
    recovery_database, artifact_services, monkeypatch
):
    db, session_factory, user = recovery_database
    repo = _completed_repository(user)
    db.add(repo)
    db.commit()
    marker = artifact_services.clone / "main.py"
    original_profile_flag = artifact_services.profiles.present

    monkeypatch.setattr(coordinator, "clone_service", artifact_services.clone_service)
    monkeypatch.setattr(coordinator, "indexing_service", artifact_services.indexing)

    recovered = recover_stale_indexing_jobs(session_factory, validate_completed_artifacts=True)

    db.refresh(repo)
    assert recovered == 0
    assert repo.status == "ready"
    assert repo.progress_pct == 100
    assert marker.is_file()
    assert artifact_services.bm25.is_index_valid(REPOSITORY_ID) is True
    assert artifact_services.profiles.present is original_profile_flag


def test_new_connected_repository_is_not_defaulted_to_fully_indexed(recovery_database):
    db, _session_factory, user = recovery_database
    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=987655,
        name="not-indexed",
        full_name="acme/not-indexed",
        html_url="https://github.com/acme/not-indexed",
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)

    assert repo.status == "connected"
    assert repo.stage == "connected"
    assert repo.progress_pct == 0
    assert repo.indexing_completed_at is None


def test_startup_demotes_legacy_ready_row_without_indexing_completion(recovery_database):
    db, session_factory, user = recovery_database
    repo = _completed_repository(user)
    repo.indexing_completed_at = None
    db.add(repo)
    db.commit()

    recovered = recover_stale_indexing_jobs(session_factory, validate_completed_artifacts=True)

    db.refresh(repo)
    assert recovered == 1
    assert repo.status == "connected"
    assert repo.stage == "connected"
    assert repo.progress_pct == 0
    assert repo.indexing_completed_at is None


def test_startup_marks_interrupted_job_failed_without_deleting_clone(
    recovery_database, artifact_services, monkeypatch
):
    db, session_factory, user = recovery_database
    repo = _completed_repository(user)
    repo.status = "indexing"
    repo.stage = "embedding"
    repo.progress_pct = 65
    repo.indexing_completed_at = None
    db.add(repo)
    db.commit()
    marker = artifact_services.clone / "main.py"

    monkeypatch.setattr(coordinator, "clone_service", artifact_services.clone_service)
    monkeypatch.setattr(coordinator, "indexing_service", artifact_services.indexing)

    recovered = recover_stale_indexing_jobs(session_factory, validate_completed_artifacts=True)

    db.refresh(repo)
    assert recovered == 1
    assert repo.status == "failed"
    assert "interrupted" in repo.error_message.lower()
    assert marker.is_file()
