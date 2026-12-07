import json
import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.core.auth import get_authenticated_user, get_optional_authenticated_user
from app.core.database import SessionLocal, get_db
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.github_repository import PublicRepositoryRequest
from app.schemas.repository import ConnectedRepositoryResponse, RepositoryStatusResponse
from app.services.github.github_service import GitHubService
from app.services.indexing.indexing_coordinator import coordinator
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.repository.clone_service import CloneService
from app.services.repository.current_repository_service import CurrentRepositoryService
from app.services.repository_cleanup_service import (
    RepositoryCleanupError,
    disconnect_repository_with_cleanup,
)
from app.services.repository_service import (
    get_active_repository,
    list_user_repositories,
    select_active_repository,
    to_response,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/repositories",
    tags=["Repositories"],
)

github_service = GitHubService()
clone_service = CloneService()
current_repository_service = CurrentRepositoryService()
indexing_service = RepositoryIndexingService()


@router.post("/public")
async def analyze_public_repository(
    request: PublicRepositoryRequest,
    user: User | None = Depends(get_optional_authenticated_user),
    db: Session = Depends(get_db),
    x_github_access_token: str | None = Header(None, alias="X-GitHub-Access-Token"),
    background: bool = Query(default=False),
):
    if x_github_access_token and user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to connect repository with access token.",
        )

    try:
        # Validate and get repository details from GitHub (supports private repo if token provided)
        if x_github_access_token:
            repository = github_service.get_public_repository(
                str(request.url),
                auth_token=x_github_access_token,
            )
        else:
            repository = github_service.get_public_repository(str(request.url))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # Duplicate job prevention: ensure only one indexing job can run per repository at a time
    if coordinator.is_job_active(user.id if user else None, repository.github_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Repository indexing is already in progress for '{repository.full_name}'.",
        )

    db_repo_id: str | None = None
    target_repo_uuid: uuid.UUID | None = None

    # Check if this repository is already actively being indexed
    if coordinator.is_job_active(user.id if user else None, repository.github_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repository indexing is already in progress.",
        )

    # If user is authenticated, prepare/create repository record in PostgreSQL
    if user is not None:
        existing_repo = (
            db.query(ConnectedRepository)
            .filter(
                ConnectedRepository.user_id == user.id,
                (ConnectedRepository.github_repo_id == repository.github_id)
                | (ConnectedRepository.full_name == repository.full_name),
            )
            .first()
        )

        if existing_repo and existing_repo.status == "indexing":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Repository indexing is already in progress.",
            )

        # Deactivate previous active repositories for this user
        db.query(ConnectedRepository).filter(ConnectedRepository.user_id == user.id).update(
            {"is_active": False}
        )

        now = datetime.now(UTC)
        if existing_repo:
            existing_repo.is_active = True
            existing_repo.status = "indexing"
            existing_repo.stage = "queued"
            existing_repo.progress_pct = 5
            existing_repo.error_message = None
            existing_repo.indexing_started_at = now
            existing_repo.indexing_completed_at = None
            existing_repo.stars = repository.stars
            existing_repo.forks = repository.forks
            existing_repo.description = repository.description
            existing_repo.language = repository.language
            existing_repo.is_private = (repository.visibility == "private")
            existing_repo.default_branch = repository.default_branch
            existing_repo.html_url = str(repository.html_url)
            db.commit()
            db.refresh(existing_repo)
            target_repo_uuid = existing_repo.id
            db_repo_id = str(existing_repo.id)
        else:
            new_repo = ConnectedRepository(
                user_id=user.id,
                github_repo_id=repository.github_id,
                name=repository.name,
                full_name=repository.full_name,
                description=repository.description,
                language=repository.language,
                stars=repository.stars,
                forks=repository.forks,
                is_private=(repository.visibility == "private"),
                default_branch=repository.default_branch,
                html_url=str(repository.html_url),
                is_active=True,
                status="indexing",
                stage="queued",
                progress_pct=5,
                error_message=None,
                indexing_started_at=now,
            )
            db.add(new_repo)
            db.commit()
            db.refresh(new_repo)
            target_repo_uuid = new_repo.id
            db_repo_id = str(new_repo.id)

    # Background asynchronous indexing execution
    if background:
        current_repository_service.save(repository)
        try:
            coordinator.enqueue_pipeline(
                db_factory=SessionLocal,
                repo_db_id=target_repo_uuid,
                user_id=user.id if user else None,
                github_repo_id=repository.github_id,
                clone_url=str(repository.clone_url),
                repository_name=repository.name,
                full_name=repository.full_name,
                auth_token=x_github_access_token,
            )
        except ValueError as exc:
            if target_repo_uuid:
                conflicted_repo = (
                    db.query(ConnectedRepository)
                    .filter(ConnectedRepository.id == target_repo_uuid)
                    .first()
                )
                if conflicted_repo:
                    conflicted_repo.status = "failed"
                    conflicted_repo.stage = "failed"
                    conflicted_repo.progress_pct = 0
                    conflicted_repo.error_message = (
                        "Another indexing job is already active for this repository. "
                        "Retry after it finishes."
                    )
                    conflicted_repo.indexing_completed_at = datetime.now(UTC)
                    db.commit()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            )

        repo_dict = (
            repository.model_dump()
            if hasattr(repository, "model_dump")
            else (repository.dict() if hasattr(repository, "dict") else dict(repository))
        )
        return Response(
            status_code=status.HTTP_202_ACCEPTED,
            content=json.dumps(
                {
                    "repository": repo_dict,
                    "connected_repository_id": db_repo_id,
                    "status": "indexing",
                    "stage": "queued",
                    "progress_pct": 5,
                    "message": "Repository indexing queued in background.",
                },
                default=str,
            ),
            media_type="application/json",
        )

    # Synchronous indexing execution uses the same process-local duplicate guard and
    # global concurrency semaphore as background jobs.
    try:
        with coordinator.synchronous_job(user.id if user else None, repository.github_id):
            # Synchronous indexing execution (with stage progression updates)
            def update_sync_stage(
                stage: str, pct: int, err: str | None = None, ready: bool = False
            ):
                if target_repo_uuid and user:
                    try:
                        r = (
                            db.query(ConnectedRepository)
                            .filter(ConnectedRepository.id == target_repo_uuid)
                            .first()
                        )
                        if r:
                            r.stage = stage
                            r.progress_pct = pct
                            if ready:
                                r.status = "ready"
                                r.indexing_completed_at = datetime.now(UTC)
                            if err:
                                r.status = "failed"
                                r.error_message = err
                                r.indexing_completed_at = datetime.now(UTC)
                            db.commit()
                    except Exception as sync_db_err:
                        logger.warning("Error updating sync stage: %s", sync_db_err)

            try:
                update_sync_stage("cloning", 15)
                clone_kwargs = {
                    "clone_url": str(repository.clone_url),
                    "repository_name": repository.name,
                    "storage_identity": repository.github_id,
                }
                if x_github_access_token:
                    clone_kwargs["auth_token"] = x_github_access_token
                local_path = clone_service.clone_repository(**clone_kwargs)
            except ValueError as exc:
                update_sync_stage("failed", 0, str(exc))
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            except RuntimeError as exc:
                update_sync_stage("failed", 0, str(exc))
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                ) from exc

            try:
                update_sync_stage("embedding", 50)
                indexing_result = indexing_service.index_repository(
                    local_path,
                    repository_id=repository.full_name,
                )
                update_sync_stage("completed", 100, ready=True)
            except Exception as exc:
                update_sync_stage("failed", 0, str(exc))
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Indexing failed: {exc}",
                ) from exc

            current_repository_service.save(repository)
            return {
                "repository": repository,
                "local_path": local_path,
                "indexing": indexing_result,
                "connected_repository_id": db_repo_id,
                "status": "ready",
                "stage": "completed",
                "progress_pct": 100,
            }
    except ValueError as exc:
        if target_repo_uuid:
            conflicted_repo = (
                db.query(ConnectedRepository)
                .filter(ConnectedRepository.id == target_repo_uuid)
                .first()
            )
            if conflicted_repo:
                conflicted_repo.status = "failed"
                conflicted_repo.stage = "failed"
                conflicted_repo.progress_pct = 0
                conflicted_repo.error_message = (
                    "Another indexing job is already active for this repository. "
                    "Retry after it finishes."
                )
                conflicted_repo.indexing_completed_at = datetime.now(UTC)
                db.commit()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repository indexing is already in progress.",
        ) from exc


@router.get("/current")
async def get_current_repository(
    user: User | None = Depends(get_optional_authenticated_user),
    db: Session = Depends(get_db),
):
    """
    Returns the user's currently active repository.
    When authenticated, strictly reads the user-scoped active selection from PostgreSQL.
    Falls back to current_repository_service only for unauthenticated legacy test requests.
    """
    if user is not None:
        active_repo = get_active_repository(db, user_id=user.id)
        if active_repo:
            owner = active_repo.full_name.split("/")[0] if "/" in active_repo.full_name else ""
            return {
                "github_id": active_repo.github_repo_id,
                "name": active_repo.name,
                "full_name": active_repo.full_name,
                "owner": owner,
                "description": active_repo.description,
                "language": active_repo.language,
                "stars": active_repo.stars,
                "forks": active_repo.forks,
                "default_branch": active_repo.default_branch,
                "visibility": "private" if active_repo.is_private else "public",
                "html_url": active_repo.html_url,
                "updated_at": (
                    active_repo.updated_at_github.isoformat()
                    if active_repo.updated_at_github
                    else None
                ),
                "id": str(active_repo.id),
                "is_active": True,
                "status": getattr(active_repo, "status", "ready"),
                "stage": getattr(active_repo, "stage", "completed"),
                "progress_pct": getattr(active_repo, "progress_pct", 100),
                "error_message": getattr(active_repo, "error_message", None),
                "indexing_started_at": (
                    active_repo.indexing_started_at.isoformat()
                    if active_repo.indexing_started_at
                    else None
                ),
                "indexing_completed_at": (
                    active_repo.indexing_completed_at.isoformat()
                    if active_repo.indexing_completed_at
                    else None
                ),
            }
        return None

    return current_repository_service.load()


@router.get("/current/status", response_model=RepositoryStatusResponse)
async def get_current_repository_status(
    user: User | None = Depends(get_optional_authenticated_user),
    db: Session = Depends(get_db),
):
    """
    Returns the real-time indexing status and stage progression of the user's active repository.
    """
    if user is not None:
        active_repo = get_active_repository(db, user_id=user.id)
        if not active_repo:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No active repository connected.",
            )
        return RepositoryStatusResponse(
            repository_id=str(active_repo.id),
            github_repo_id=active_repo.github_repo_id,
            name=active_repo.name,
            full_name=active_repo.full_name,
            status=getattr(active_repo, "status", "ready"),
            stage=getattr(active_repo, "stage", "completed"),
            progress_pct=getattr(active_repo, "progress_pct", 100),
            error_message=getattr(active_repo, "error_message", None),
            indexing_started_at=active_repo.indexing_started_at,
            indexing_completed_at=active_repo.indexing_completed_at,
            is_active=active_repo.is_active,
        )

    curr = current_repository_service.load()
    if not curr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No repository connected.",
        )
    return RepositoryStatusResponse(
        repository_id=str(curr.get("github_id", "0")),
        github_repo_id=curr.get("github_id"),
        name=curr.get("name", ""),
        full_name=curr.get("full_name") or curr.get("name", ""),
        status="ready",
        stage="completed",
        progress_pct=100,
        is_active=True,
    )


@router.get("/{repository_id}/status", response_model=RepositoryStatusResponse)
async def get_repository_status(
    repository_id: str,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    """
    Returns the real-time indexing status and stage progression for a specific repository
    owned by the authenticated user.
    """
    try:
        repo_uuid = uuid.UUID(repository_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Invalid repository ID format: {repository_id}",
        )

    target_repo = (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.id == repo_uuid, ConnectedRepository.user_id == user.id)
        .first()
    )
    if not target_repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Repository not found or does not belong to user.",
        )

    return RepositoryStatusResponse(
        repository_id=str(target_repo.id),
        github_repo_id=target_repo.github_repo_id,
        name=target_repo.name,
        full_name=target_repo.full_name,
        status=getattr(target_repo, "status", "ready"),
        stage=getattr(target_repo, "stage", "completed"),
        progress_pct=getattr(target_repo, "progress_pct", 100),
        error_message=getattr(target_repo, "error_message", None),
        indexing_started_at=target_repo.indexing_started_at,
        indexing_completed_at=target_repo.indexing_completed_at,
        is_active=target_repo.is_active,
    )


@router.get("/user", response_model=list[ConnectedRepositoryResponse])
async def get_user_repositories_endpoint(
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    """Returns all repositories connected by the authenticated user."""
    repos = list_user_repositories(db, user_id=user.id)
    return [ConnectedRepositoryResponse(**to_response(r)) for r in repos]


@router.post("/{repository_id}/select", response_model=ConnectedRepositoryResponse)
async def select_repository_endpoint(
    repository_id: str,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    """Switches the active repository selection for the authenticated user."""
    repo = select_active_repository(db, user_id=user.id, repository_id=repository_id)
    return ConnectedRepositoryResponse(**to_response(repo))


@router.get("/current/profile")
async def get_current_repository_profile(
    user: User | None = Depends(get_optional_authenticated_user),
    db: Session = Depends(get_db),
):
    repo_id: str | None = None
    repo_name: str | None = None

    if user is not None:
        active_repo = get_active_repository(db, user_id=user.id)
        if active_repo:
            repo_id = active_repo.full_name
            repo_name = active_repo.name
    else:
        repository = current_repository_service.load()
        if repository:
            repo_id = repository.get("full_name") or repository["name"]
            repo_name = repository["name"]

    if not repo_id:
        return None

    profile = indexing_service.get_repository_profile(repo_id)
    if profile is None and repo_name and repo_id != repo_name:
        profile = indexing_service.get_repository_profile(repo_name)
    return profile


@router.delete("/current")
async def delete_current_repository(
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    pending_cleanup = (
        db.query(ConnectedRepository)
        .filter(
            ConnectedRepository.user_id == user.id,
            ConnectedRepository.status == "disconnecting",
        )
        .order_by(ConnectedRepository.connected_at.desc())
        .first()
    )
    active_repo = pending_cleanup or get_active_repository(db, user_id=user.id)
    if not active_repo:
        return {"success": False, "message": "No repository connected."}
    if active_repo.status == "indexing" or coordinator.is_job_active(
        user.id, active_repo.github_repo_id
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot disconnect a repository while indexing is in progress.",
        )
    try:
        disconnect_repository_with_cleanup(
            db,
            active_repo,
            indexing_service=indexing_service,
            clone_service=clone_service,
        )
    except RepositoryCleanupError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {"success": True, "message": f"Repository '{active_repo.name}' disconnected."}


@router.delete("/{repository_id}")
async def delete_repository_by_id(
    repository_id: str,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    """Disconnects a specific repository owned by the authenticated user."""
    try:
        repo_uuid = uuid.UUID(repository_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Invalid repository ID format: {repository_id}",
        )

    target_repo = (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.id == repo_uuid, ConnectedRepository.user_id == user.id)
        .first()
    )
    if not target_repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Repository not found or does not belong to user.",
        )

    if target_repo.status == "indexing" or coordinator.is_job_active(
        user.id, target_repo.github_repo_id
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot disconnect a repository while indexing is in progress.",
        )

    repo_name = target_repo.name
    try:
        disconnect_repository_with_cleanup(
            db,
            target_repo,
            indexing_service=indexing_service,
            clone_service=clone_service,
        )
    except RepositoryCleanupError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {"success": True, "message": f"Repository '{repo_name}' disconnected."}
