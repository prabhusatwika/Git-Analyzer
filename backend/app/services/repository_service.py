import uuid

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.repository import ConnectRepositoryRequest


def get_or_create_user(
    db: Session,
    *,
    github_user_id: str,
    github_username: str,
    email: str | None = None,
) -> User:
    user = db.query(User).filter(User.github_user_id == github_user_id).first()
    if user:
        if github_username and user.github_username != github_username:
            user.github_username = github_username
        if email and user.email != email:
            user.email = email
        db.commit()
        db.refresh(user)
        return user

    user = User(
        github_user_id=github_user_id,
        github_username=github_username,
        email=email,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_connected_repository(db: Session, *, github_user_id: str) -> ConnectedRepository | None:
    """Returns the user's active connected repository, or None."""
    user = db.query(User).filter(User.github_user_id == github_user_id).first()
    if not user:
        return None
    return get_active_repository(db, user_id=user.id)


def get_active_repository(db: Session, *, user_id: uuid.UUID) -> ConnectedRepository | None:
    """Returns the user's explicitly active repository, or the most recent."""
    active = (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.user_id == user_id, ConnectedRepository.is_active == True)  # noqa: E712
        .first()
    )
    if active:
        return active
    return (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.user_id == user_id)
        .order_by(ConnectedRepository.connected_at.desc())
        .first()
    )


def list_user_repositories(db: Session, *, user_id: uuid.UUID) -> list[ConnectedRepository]:
    """Returns all connected repositories for the given user, ordered by connection date."""
    return (
        db.query(ConnectedRepository)
        .filter(ConnectedRepository.user_id == user_id)
        .order_by(ConnectedRepository.connected_at.desc())
        .all()
    )


def connect_repository(
    db: Session,
    *,
    github_user_id: str,
    github_username: str,
    email: str | None,
    payload: ConnectRepositoryRequest,
) -> ConnectedRepository:
    """
    Connects a repository for the authenticated user.
    Prevents duplicate connections of the same repository for the same user.
    Sets the newly connected repository as the active repository for this user.
    """
    user = get_or_create_user(
        db,
        github_user_id=github_user_id,
        github_username=github_username,
        email=email,
    )

    # Check if this exact repository is already connected for this user
    existing = (
        db.query(ConnectedRepository)
        .filter(
            ConnectedRepository.user_id == user.id,
            (ConnectedRepository.github_repo_id == payload.github_repo_id)
            | (ConnectedRepository.full_name == payload.full_name),
        )
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repository is already connected for this user.",
        )

    # Deactivate previous repositories for this user
    db.query(ConnectedRepository).filter(ConnectedRepository.user_id == user.id).update(
        {"is_active": False}
    )

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=payload.github_repo_id,
        name=payload.name,
        full_name=payload.full_name,
        description=payload.description,
        language=payload.language,
        stars=payload.stars,
        forks=payload.forks,
        is_private=payload.is_private,
        default_branch=payload.default_branch,
        html_url=payload.html_url,
        updated_at_github=payload.updated_at_github,
        is_active=True,
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return repo


def select_active_repository(
    db: Session,
    *,
    user_id: uuid.UUID,
    repository_id: uuid.UUID | str,
) -> ConnectedRepository:
    """
    Switches the user's active repository to the specified repository ID.
    Strictly enforces repository ownership.
    """
    if isinstance(repository_id, str):
        try:
            repo_uuid = uuid.UUID(repository_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Invalid repository ID format: {repository_id}",
            )
    else:
        repo_uuid = repository_id

    repo = db.query(ConnectedRepository).filter(ConnectedRepository.id == repo_uuid).first()
    if not repo:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Connected repository not found.",
        )

    if repo.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: user does not own this repository.",
        )

    # Deactivate all other repos for this user
    db.query(ConnectedRepository).filter(ConnectedRepository.user_id == user_id).update(
        {"is_active": False}
    )
    repo.is_active = True
    db.commit()
    db.refresh(repo)
    return repo


def disconnect_repository(
    db: Session,
    *,
    github_user_id: str | None = None,
    user_id: uuid.UUID | None = None,
    repository_id: uuid.UUID | str | None = None,
) -> None:
    """
    Disconnects a repository for the specified user.
    If repository_id is provided, disconnects that specific repository.
    Otherwise, disconnects the user's active repository.
    """
    if user_id is None and github_user_id is not None:
        user = db.query(User).filter(User.github_user_id == github_user_id).first()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found.",
            )
        user_id = user.id

    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User identifier required for disconnect.",
        )

    target_repo: ConnectedRepository | None = None
    if repository_id is not None:
        if isinstance(repository_id, str):
            try:
                repo_uuid = uuid.UUID(repository_id)
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Invalid repository ID format: {repository_id}",
                )
        else:
            repo_uuid = repository_id

        target_repo = (
            db.query(ConnectedRepository)
            .filter(ConnectedRepository.id == repo_uuid, ConnectedRepository.user_id == user_id)
            .first()
        )
        if not target_repo:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Repository not found or does not belong to user.",
            )
    else:
        target_repo = get_active_repository(db, user_id=user_id)
        if not target_repo:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No connected repository found.",
            )

    was_active = target_repo.is_active
    db.delete(target_repo)
    db.commit()

    # If the disconnected repo was active, activate the next most recent repository if one exists
    if was_active:
        next_repo = (
            db.query(ConnectedRepository)
            .filter(ConnectedRepository.user_id == user_id)
            .order_by(ConnectedRepository.connected_at.desc())
            .first()
        )
        if next_repo:
            next_repo.is_active = True
            db.commit()


def to_response(repo: ConnectedRepository) -> dict:
    return {
        "id": str(repo.id),
        "github_repo_id": repo.github_repo_id,
        "name": repo.name,
        "full_name": repo.full_name,
        "description": repo.description,
        "language": repo.language,
        "stars": repo.stars,
        "forks": repo.forks,
        "is_private": repo.is_private,
        "default_branch": repo.default_branch,
        "html_url": repo.html_url,
        "updated_at_github": repo.updated_at_github,
        "connected_at": repo.connected_at,
        "is_active": getattr(repo, "is_active", True),
        "status": getattr(repo, "status", "connected"),
        "stage": getattr(repo, "stage", "connected"),
        "progress_pct": getattr(repo, "progress_pct", 0),
        "error_message": getattr(repo, "error_message", None),
        "indexing_started_at": getattr(repo, "indexing_started_at", None),
        "indexing_completed_at": getattr(repo, "indexing_completed_at", None),
    }
