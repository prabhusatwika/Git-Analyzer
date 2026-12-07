from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.core.auth import get_authenticated_user, get_optional_authenticated_user
from app.core.database import get_db
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.indexing.indexing_coordinator import coordinator
from app.schemas.repository import (
    ConnectedRepositoryResponse,
    ConnectRepositoryRequest,
)
from app.services.repository_service import (
    connect_repository,
    get_connected_repository,
    to_response,
)

router = APIRouter(
    prefix="/repositories",
    tags=["Connected Repositories"],
)


@router.post(
    "/connect",
    response_model=ConnectedRepositoryResponse,
    status_code=status.HTTP_201_CREATED,
)
def connect_repository_endpoint(
    payload: ConnectRepositoryRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_optional_authenticated_user),
    github_user_id: str | None = Header(default=None, alias="X-GitHub-User-Id"),
    github_username: str | None = Header(default=None, alias="X-GitHub-Username"),
    email: str | None = Header(default=None, alias="X-GitHub-Email"),
):
    uid = auth_user.github_user_id if auth_user else (github_user_id or "unknown")
    uname = auth_user.github_username if auth_user else (github_username or uid)
    uemail = auth_user.email if auth_user else email

    repository = connect_repository(
        db,
        github_user_id=uid,
        github_username=uname,
        email=uemail,
        payload=payload,
    )
    return to_response(repository)


@router.get("/connected", response_model=ConnectedRepositoryResponse | None)
def get_connected_repository_endpoint(
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_optional_authenticated_user),
    github_user_id: str | None = Header(default=None, alias="X-GitHub-User-Id"),
):
    uid = auth_user.github_user_id if auth_user else github_user_id
    if not uid:
        return None
    repository = get_connected_repository(db, github_user_id=uid)
    return to_response(repository) if repository else None


@router.delete("/disconnect", status_code=status.HTTP_204_NO_CONTENT)
def disconnect_repository_endpoint(
    db: Session = Depends(get_db),
    auth_user: User = Depends(get_authenticated_user),
):
    from app.api.v1 import repositories as repository_api
    from app.services.repository_cleanup_service import (
        RepositoryCleanupError,
        disconnect_repository_with_cleanup,
    )
    from app.services.repository_service import get_active_repository

    pending = (
        db.query(ConnectedRepository)
        .filter(
            ConnectedRepository.user_id == auth_user.id,
            ConnectedRepository.status == "disconnecting",
        )
        .order_by(ConnectedRepository.connected_at.desc())
        .first()
    )
    repository = pending or get_active_repository(db, user_id=auth_user.id)
    if not repository:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    if repository.status == "indexing" or coordinator.is_job_active(
        auth_user.id, repository.github_repo_id
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot disconnect a repository while indexing is in progress.",
        )
    try:
        disconnect_repository_with_cleanup(
            db,
            repository,
            indexing_service=repository_api.indexing_service,
            clone_service=repository_api.clone_service,
        )
    except RepositoryCleanupError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
