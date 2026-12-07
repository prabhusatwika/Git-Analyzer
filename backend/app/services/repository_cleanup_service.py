"""Retryable, repository-scoped cleanup for disconnected repositories."""

import logging
import uuid

from sqlalchemy.orm import Session

from app.models.connected_repository import ConnectedRepository

logger = logging.getLogger(__name__)


class RepositoryCleanupError(RuntimeError):
    """Raised when repository cleanup is incomplete and must be retried."""


def _invalidate_architecture_caches(repository_id: uuid.UUID) -> None:
    """Evict process-local architecture caches after a repository is disconnected."""
    graph_services = []
    try:
        from app.api.v1.analysis import graph_service

        graph_services.append(graph_service)
    except Exception:
        logger.exception("Could not load the analysis architecture cache for invalidation.")
    try:
        from app.api.v1.chat import rag_service

        graph_services.append(rag_service.architecture_retriever.graph_service)
    except Exception:
        logger.exception("Could not load the chat architecture cache for invalidation.")

    seen: set[int] = set()
    for service in graph_services:
        if id(service) in seen:
            continue
        seen.add(id(service))
        caches = [
            getattr(service, "graph_cache", None),
            getattr(getattr(service, "declaration_service", None), "cache", None),
            getattr(getattr(service, "api_discovery_service", None), "cache", None),
            getattr(getattr(service, "database_schema_service", None), "cache", None),
            getattr(getattr(service, "auth_flow_service", None), "cache", None),
            getattr(getattr(service, "execution_flow_service", None), "cache", None),
            getattr(getattr(service, "impact_service", None), "cache", None),
        ]
        for cache in caches:
            invalidate = getattr(cache, "invalidate_repository", None)
            if callable(invalidate):
                invalidate(repository_id)


def _remaining_repository_references(
    db: Session,
    repository: ConnectedRepository,
    *,
    field: str,
) -> int:
    column = getattr(ConnectedRepository, field)
    identity = getattr(repository, field)
    return (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.id != repository.id, column == identity)
        .count()
    )


def disconnect_repository_with_cleanup(
    db: Session,
    repository: ConnectedRepository,
    *,
    indexing_service,
    clone_service,
) -> None:
    """Disable chat access, clean scoped artifacts, then remove the ownership row.

    The existing connected-repository row is a durable retry marker. If cleanup
    fails it remains inactive with status ``disconnecting`` and chat rejects it.
    Re-running this function is safe because each artifact deletion is idempotent.
    """
    if repository.status == "indexing":
        raise RepositoryCleanupError("Cannot disconnect a repository while indexing.")

    repository.is_active = False
    repository.status = "disconnecting"
    repository.stage = "cleanup_pending"
    repository.error_message = None
    db.commit()

    try:
        other_canonical_refs = _remaining_repository_references(
            db, repository, field="full_name"
        )
        if other_canonical_refs == 0:
            deletion_result = indexing_service.delete_repository_embeddings(
                repository.name,
                repository_id=repository.full_name,
            )
            if deletion_result is False:
                raise RuntimeError("Dense repository artifact cleanup failed.")
            indexing_service.delete_repository_bm25_index(repository.full_name)
            indexing_service.delete_repository_profile(repository.full_name)

        other_clone_refs = _remaining_repository_references(
            db, repository, field="github_repo_id"
        )
        if other_clone_refs == 0:
            clone_service.delete_repository(
                repository.name,
                storage_identity=repository.github_repo_id,
            )
    except Exception as exc:
        repository.stage = "cleanup_failed"
        repository.error_message = "Repository artifact cleanup is incomplete."
        db.commit()
        logger.exception("Repository artifact cleanup failed; retry is required.")
        raise RepositoryCleanupError(
            "Repository cleanup is incomplete. The repository is unavailable to chat; retry cleanup."
        ) from exc

    _invalidate_architecture_caches(repository.id)
    user_id = repository.user_id
    db.delete(repository)
    db.flush()
    active_repository = (
        db.query(ConnectedRepository)
        .filter(
            ConnectedRepository.user_id == user_id,
            ConnectedRepository.is_active.is_(True),
            ConnectedRepository.status != "disconnecting",
        )
        .first()
    )
    if active_repository is None:
        next_repository = (
            db.query(ConnectedRepository)
            .filter(
                ConnectedRepository.user_id == user_id,
                ConnectedRepository.status != "disconnecting",
            )
            .order_by(ConnectedRepository.connected_at.desc())
            .first()
        )
        if next_repository is not None:
            next_repository.is_active = True
    db.commit()
