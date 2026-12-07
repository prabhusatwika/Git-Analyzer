import logging
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.connected_repository import ConnectedRepository
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.repository.clone_service import CloneService

logger = logging.getLogger(__name__)


class IndexingCoordinator:
    """
    Coordinates asynchronous, thread-safe repository indexing with bounded concurrency,
    stage progression tracking, duplicate prevention, and crash recovery.
    """

    def __init__(
        self,
        max_concurrent: int | None = None,
        clone_service: CloneService | None = None,
        indexing_service: RepositoryIndexingService | None = None,
    ):
        concurrency = (
            getattr(settings, "MAX_CONCURRENT_INDEXING_JOBS", 2)
            if max_concurrent is None
            else max_concurrent
        )
        self.semaphore = threading.BoundedSemaphore(value=max(1, concurrency))
        self.clone_service = clone_service or CloneService()
        self.indexing_service = indexing_service or RepositoryIndexingService()
        # Indexed artifacts and clone paths are shared by GitHub repository ID, so a
        # repository can only have one active writer even when multiple tenants connect it.
        self._active_jobs: dict[int, str] = {}
        self._threads: set[threading.Thread] = set()
        self._lock = threading.Lock()

    def is_job_active(self, user_id: uuid.UUID | None, github_repo_id: int) -> bool:
        """Checks if a repository indexing job is currently queued or running."""
        key = github_repo_id
        with self._lock:
            return key in self._active_jobs

    def _register_job(self, user_id: uuid.UUID | None, github_repo_id: int) -> None:
        key = github_repo_id
        with self._lock:
            if key in self._active_jobs:
                raise ValueError(f"Indexing already in progress for repository {github_repo_id}")
            self._active_jobs[key] = "queued"

    def _unregister_job(self, user_id: uuid.UUID | None, github_repo_id: int) -> None:
        key = github_repo_id
        with self._lock:
            self._active_jobs.pop(key, None)

    @contextmanager
    def synchronous_job(self, user_id: uuid.UUID | None, github_repo_id: int):
        """Reserves a repository and a global concurrency slot for synchronous indexing."""
        self._register_job(user_id, github_repo_id)
        try:
            with self.semaphore:
                yield
        finally:
            self._unregister_job(user_id, github_repo_id)

    def wait_for_shutdown(self, timeout: float = 30.0) -> None:
        """Waits a bounded period for active background jobs during graceful shutdown.

        Jobs that outlive this grace period are left for startup recovery to mark failed.
        The coordinator does not claim durable ownership or force-cancel running work.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)

    def _update_stage(
        self,
        db_factory: Callable[[], Session],
        repo_id: uuid.UUID | None,
        status: str,
        stage: str,
        progress_pct: int,
        error_message: str | None = None,
        completed: bool = False,
    ) -> None:
        """Persists stage and progress updates directly to the database."""
        if repo_id is None:
            return

        db: Session | None = None
        try:
            db = db_factory()
            repo = db.query(ConnectedRepository).filter(ConnectedRepository.id == repo_id).first()
            if repo:
                # Protect terminal states from being overwritten by delayed in-flight updates
                if repo.status in ("ready", "failed") and status == "indexing":
                    return
                repo.status = status
                repo.stage = stage
                repo.progress_pct = progress_pct
                if error_message:
                    repo.error_message = error_message
                if completed:
                    repo.indexing_completed_at = datetime.now(UTC)
                db.commit()
        except Exception as exc:
            logger.warning("Failed updating indexing stage in DB for repo %s: %s", repo_id, exc)
            if db is not None:
                db.rollback()
        finally:
            if db is not None:
                db.close()

    def run_pipeline(
        self,
        *,
        db_factory: Callable[[], Session],
        repo_db_id: uuid.UUID | None,
        user_id: uuid.UUID | None,
        github_repo_id: int,
        clone_url: str,
        repository_name: str,
        full_name: str,
        auth_token: str | None = None,
        run_arch_analysis: bool = True,
        _already_registered: bool = False,
    ) -> dict[str, Any]:
        """
        Executes the end-to-end cloning and indexing pipeline with bounded concurrency
        and explicit stage reporting.
        """
        if not _already_registered:
            self._register_job(user_id, github_repo_id)
        timings: dict[str, float] = {}
        pipeline_start = time.perf_counter()

        logger.info(
            "Starting indexing pipeline for '%s' (repo_id=%s, user_id=%s)",
            full_name,
            repo_db_id,
            user_id,
        )
        try:
            self._update_stage(db_factory, repo_db_id, "indexing", "queued", 5)
            # 1. Acquire bounded concurrency slot
            with self.semaphore:
                # 2. Cloning stage
                self._update_stage(db_factory, repo_db_id, "indexing", "cloning", 15)
                clone_start = time.perf_counter()
                local_path = self.clone_service.clone_repository(
                    clone_url=clone_url,
                    repository_name=repository_name,
                    auth_token=auth_token,
                    storage_identity=github_repo_id,
                )
                timings["clone_ms"] = (time.perf_counter() - clone_start) * 1000.0

                # 3. Parsing & Discovery stage
                self._update_stage(db_factory, repo_db_id, "indexing", "parsing", 30)
                parse_start = time.perf_counter()
                parser = getattr(self.indexing_service.chunk_service, "parser", None)
                discovery = parser.discover_files(local_path) if parser else None
                timings["parse_ms"] = (time.perf_counter() - parse_start) * 1000.0

                # 4. Chunking stage
                self._update_stage(db_factory, repo_db_id, "indexing", "chunking", 45)
                chunk_start = time.perf_counter()
                chunk_result = self.indexing_service.chunk_service.create_chunks(
                    local_path,
                    repository_id=full_name,
                    discovery=discovery,
                )
                chunks = chunk_result["chunks"]
                timings["chunk_ms"] = (time.perf_counter() - chunk_start) * 1000.0

                # 5. Embedding & Vector Indexing stage
                self._update_stage(db_factory, repo_db_id, "indexing", "embedding", 65)
                embed_start = time.perf_counter()
                from app.services.indexing.repository_indexing_service import (
                    _validate_positive_batch_size,
                    persist_chunks_in_batches,
                )

                emb_batch = _validate_positive_batch_size(
                    self.indexing_service.embedding_batch_size, "embedding_batch_size"
                )
                upsert_batch = _validate_positive_batch_size(
                    self.indexing_service.vector_upsert_batch_size, "vector_upsert_batch_size"
                )

                stored, batches_completed, stale_deleted = persist_chunks_in_batches(
                    chunks=chunks,
                    repository_name=repository_name,
                    repository_id=full_name,
                    embedding_model=self.indexing_service.embedding_service,
                    chroma_service=self.indexing_service.chroma_service,
                    embedding_batch_size=emb_batch,
                    vector_upsert_batch_size=upsert_batch,
                )
                timings["embed_and_upsert_ms"] = (time.perf_counter() - embed_start) * 1000.0

                # 6. BM25 & Profile stage
                self._update_stage(db_factory, repo_db_id, "indexing", "vector_indexing", 80)
                bm25_start = time.perf_counter()
                bm25_path = self.indexing_service._get_bm25_service().build_index(
                    repository_id=full_name,
                    repository_name=repository_name,
                    chunks=chunks,
                )
                profile, profile_path = (
                    self.indexing_service._get_profile_service().generate_and_save_profile(
                        local_path,
                        repository_id=full_name,
                        discovery=discovery,
                        chunks=chunks,
                    )
                )
                timings["bm25_and_profile_ms"] = (time.perf_counter() - bm25_start) * 1000.0

                # 7. Architecture Analysis stage
                if run_arch_analysis and repo_db_id is not None:
                    self._update_stage(
                        db_factory, repo_db_id, "indexing", "architecture_analysis", 90
                    )
                    arch_start = time.perf_counter()
                    try:
                        from app.services.architecture.graph_service import ArchitectureGraphService

                        arch_service = ArchitectureGraphService()
                        db = db_factory()
                        try:
                            repo_obj = (
                                db.query(ConnectedRepository)
                                .filter(ConnectedRepository.id == repo_db_id)
                                .first()
                            )
                            if repo_obj:
                                arch_service.analyze_repository(
                                    db=db,
                                    repository=repo_obj,
                                    repository_path=local_path,
                                )
                        finally:
                            db.close()
                    except Exception as arch_exc:
                        logger.warning(
                            "Architecture analysis failed during indexing for '%s': %s",
                            full_name,
                            arch_exc,
                        )
                    timings["arch_analysis_ms"] = (time.perf_counter() - arch_start) * 1000.0

                # 8. Mark Completed
                timings["total_duration_ms"] = (time.perf_counter() - pipeline_start) * 1000.0
                self._update_stage(
                    db_factory,
                    repo_db_id,
                    status="ready",
                    stage="completed",
                    progress_pct=100,
                    completed=True,
                )

                logger.info(
                    "Indexing pipeline completed for '%s' in %.2f ms. Timings: %s",
                    full_name,
                    timings["total_duration_ms"],
                    timings,
                )

                return {
                    "success": True,
                    "repository": repository_name,
                    "repository_id": full_name,
                    "local_path": local_path,
                    "chunks": len(chunks),
                    "stored": stored,
                    "batches": batches_completed,
                    "stale_deleted": stale_deleted,
                    "bm25_path": str(bm25_path),
                    "profile_path": str(profile_path),
                    "timings": timings,
                }

        except Exception as exc:
            timings["total_duration_ms"] = (time.perf_counter() - pipeline_start) * 1000.0
            err_msg = str(exc)
            if auth_token:
                err_msg = err_msg.replace(auth_token, "[REDACTED]")

            logger.error(
                "Indexing pipeline failed for '%s' at duration %.2f ms: %s",
                full_name,
                timings.get("total_duration_ms", 0.0),
                err_msg,
                exc_info=True,
            )

            self._update_stage(
                db_factory,
                repo_db_id,
                status="failed",
                stage="failed",
                progress_pct=0,
                error_message=err_msg,
                completed=True,
            )
            raise

        finally:
            self._unregister_job(user_id, github_repo_id)

    def enqueue_pipeline(
        self,
        *,
        db_factory: Callable[[], Session],
        repo_db_id: uuid.UUID | None,
        user_id: uuid.UUID | None,
        github_repo_id: int,
        clone_url: str,
        repository_name: str,
        full_name: str,
        auth_token: str | None = None,
        run_arch_analysis: bool = True,
    ) -> threading.Thread:
        """Enqueues pipeline execution in a dedicated background worker thread."""
        self._register_job(user_id, github_repo_id)
        def run_registered_pipeline() -> None:
            try:
                self.run_pipeline(
                    db_factory=db_factory,
                    repo_db_id=repo_db_id,
                    user_id=user_id,
                    github_repo_id=github_repo_id,
                    clone_url=clone_url,
                    repository_name=repository_name,
                    full_name=full_name,
                    auth_token=auth_token,
                    run_arch_analysis=run_arch_analysis,
                    _already_registered=True,
                )
            except Exception:
                # run_pipeline persists failure state and logs details.
                pass
            finally:
                with self._lock:
                    self._threads.discard(threading.current_thread())

        thread: threading.Thread | None = None
        try:
            thread = threading.Thread(
                target=run_registered_pipeline,
                daemon=True,
                name=f"indexer-{full_name}",
            )
            with self._lock:
                self._threads.add(thread)
            thread.start()
        except Exception as exc:
            if thread is not None:
                with self._lock:
                    self._threads.discard(thread)
            self._unregister_job(user_id, github_repo_id)
            self._update_stage(
                db_factory,
                repo_db_id,
                status="failed",
                stage="failed",
                progress_pct=0,
                error_message="Indexing worker could not be started. Retry this repository.",
                completed=True,
            )
            raise RuntimeError("Indexing worker could not be started.") from exc
        return thread


def _completed_repository_artifact_issues(
    repository: ConnectedRepository,
    clone_service: CloneService,
    indexing_service: RepositoryIndexingService,
) -> list[str]:
    """Returns artifact categories that prevent a completed repository being trusted."""
    issues: list[str] = []
    clone_dir = clone_service.get_repository_directory(
        repository.name,
        storage_identity=repository.github_repo_id,
    )
    if not clone_dir.is_dir():
        issues.append("repository clone")
    elif not (clone_dir / ".git").exists():
        issues.append("repository clone metadata")
    elif not clone_service.checkout_matches_remote(
        clone_dir,
        f"https://github.com/{repository.full_name}.git",
    ):
        issues.append("repository clone remote")

    bm25_service = indexing_service._get_bm25_service()
    try:
        bm25_valid = bm25_service.is_index_valid(repository.full_name)
    except Exception:
        logger.exception("Could not validate BM25 index.")
        bm25_valid = False
    if not bm25_valid:
        issues.append("BM25 index")

    try:
        profile = indexing_service._get_profile_service().load_profile(repository.full_name)
        if profile is None or profile.repository_id != repository.full_name:
            issues.append("repository profile")
    except Exception:
        logger.exception("Could not validate repository profile.")
        issues.append("repository profile")

    if bm25_valid:
        try:
            expected_vectors = bm25_service.count_documents(repository.full_name)
            vector_ids = indexing_service.chroma_service.get_vector_ids(
                repository_id=repository.full_name
            )
            if len(vector_ids) != expected_vectors:
                issues.append("ChromaDB vectors")
        except Exception:
            logger.exception("Could not validate ChromaDB vectors.")
            issues.append("ChromaDB vectors")

    return issues


def recover_stale_indexing_jobs(
    session_factory: Callable[[], Session],
    *,
    validate_completed_artifacts: bool = False,
) -> int:
    """
    Scans for repository records left in 'indexing' or unfinished stages due to
    server restarts or abnormal termination, and marks them 'failed' gracefully.
    """
    db = session_factory()
    try:
        from sqlalchemy import inspect

        bind = db.get_bind()
        if bind is None or not inspect(bind).has_table("connected_repositories"):
            return 0

        stale_repos = (
            db.query(ConnectedRepository)
            .filter(ConnectedRepository.status == "indexing")
            .all()
        )
        stale_repos = [
            repo
            for repo in stale_repos
            if not coordinator.is_job_active(repo.user_id, repo.github_repo_id)
        ]

        recovered_count = len(stale_repos)
        for repo in stale_repos:
            repo.status = "failed"
            repo.stage = "failed"
            repo.progress_pct = 0
            repo.error_message = "Indexing interrupted by server restart. Reindex this repository."
            repo.indexing_completed_at = datetime.now(UTC)

        incomplete_repos = []
        unverified_repos = []
        if validate_completed_artifacts:
            unverified_repos = (
                db.query(ConnectedRepository)
                .filter(
                    ConnectedRepository.status == "ready",
                    ConnectedRepository.indexing_completed_at.is_(None),
                )
                .all()
            )
            for repo in unverified_repos:
                repo.status = "connected"
                repo.stage = "connected"
                repo.progress_pct = 0
                repo.error_message = None

            completed_repos = (
                db.query(ConnectedRepository)
                .filter(
                    ConnectedRepository.status == "ready",
                    ConnectedRepository.indexing_completed_at.isnot(None),
                )
                .all()
            )
            for repo in completed_repos:
                try:
                    issues = _completed_repository_artifact_issues(
                        repo,
                        coordinator.clone_service,
                        coordinator.indexing_service,
                    )
                except Exception:
                    logger.exception("Could not validate persisted repository artifacts.")
                    issues = ["persistent indexing artifacts"]
                if issues:
                    repo.status = "failed"
                    repo.stage = "failed"
                    repo.progress_pct = 0
                    repo.error_message = (
                        "Persisted indexing artifacts are missing or invalid: "
                        f"{', '.join(issues)}. Reindex this repository."
                    )
                    repo.indexing_completed_at = datetime.now(UTC)
                    incomplete_repos.append(repo)

        recovered_count += len(incomplete_repos) + len(unverified_repos)
        if recovered_count:
            for repo in stale_repos:
                logger.warning(
                    "Marked interrupted indexing job failed for repository ID %s.", repo.id
                )
            db.commit()
            logger.warning(
                "Updated %d interrupted, artifact-incomplete, or unverified repository "
                "indexing state(s) on startup.",
                recovered_count,
            )
        return recovered_count
    except Exception as exc:
        logger.warning("Error recovering stale indexing jobs: %s", exc)
        db.rollback()
        return 0
    finally:
        db.close()


coordinator = IndexingCoordinator()
