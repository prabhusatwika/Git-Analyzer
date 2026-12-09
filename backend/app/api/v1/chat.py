import asyncio
import json
import queue
import threading
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.auth import get_authenticated_user
from app.core.database import get_db
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag.rag_service import RAGService

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)

rag_service = RAGService()


@router.get("/")
async def chat_health():
    return {"message": "Chat API is working"}


def _resolve_owned_active_repository(
    request: ChatRequest,
    user: User,
    db: Session,
) -> ConnectedRepository:
    generic_missing = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="No active connected repository is available for this chat request.",
    )
    requested_name = request.repository_name.strip() if request.repository_name else ""
    requested_id = request.repository_id.strip() if request.repository_id else ""
    if not requested_name and not requested_id:
        raise generic_missing

    user_repo: ConnectedRepository | None = None
    if requested_id:
        try:
            repo_uuid = uuid.UUID(requested_id)
        except (ValueError, AttributeError):
            raise generic_missing
        user_repo = (
            db.query(ConnectedRepository)
            .filter(
                ConnectedRepository.id == repo_uuid,
                ConnectedRepository.user_id == user.id,
                ConnectedRepository.is_active.is_(True),
                ConnectedRepository.status != "disconnecting",
            )
            .one_or_none()
        )
    else:
        candidates = (
            db.query(ConnectedRepository)
            .filter(
                ConnectedRepository.user_id == user.id,
                ConnectedRepository.is_active.is_(True),
                ConnectedRepository.status != "disconnecting",
                (ConnectedRepository.full_name == requested_name)
                | (ConnectedRepository.name == requested_name),
            )
            .all()
        )
        if len(candidates) == 1:
            user_repo = candidates[0]

    if user_repo is None:
        raise generic_missing

    if requested_name and requested_name not in {user_repo.name, user_repo.full_name}:
        raise generic_missing

    canonical_identities = {
        row[0]
        for row in db.query(ConnectedRepository.github_repo_id)
        .filter(ConnectedRepository.full_name == user_repo.full_name)
        .distinct()
        .all()
    }
    if len(canonical_identities) != 1:
        raise generic_missing

    return user_repo


@router.post(
    "",
    response_model=ChatResponse,
    response_model_exclude_none=True,
)
async def chat(
    request: ChatRequest,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    user_repo = _resolve_owned_active_repository(request, user, db)

    # Retrieval identity is taken only from the persisted, owned row.
    target_repo_name = user_repo.name
    target_repo_id = user_repo.full_name

    result = rag_service.ask(
        repository_name=target_repo_name,
        question=request.question,
        repository_id=target_repo_id,
        connected_repo=user_repo,
        authenticated_user_id=user.id,
        db=db,
        history=request.history,
    )

    return ChatResponse(
        answer=result["answer"],
        context_used=result["context_used"],
        sources=result["sources"],
        source_details=result.get("source_details"),
        completion_status=result.get("completion_status"),
        citation_status=result.get("citation_status"),
        citation_summary=result.get("citation_summary"),
        profile_evidence=result.get("profile_evidence"),
        profile_evidence_status=result.get("profile_evidence_status"),
        architecture_evidence=result.get("architecture_evidence"),
        architecture_context_used=result.get("architecture_context_used", False),
        architecture_entities=result.get("architecture_entities", []),
    )


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    user_repo = _resolve_owned_active_repository(request, user, db)
    target_repo_name = user_repo.name
    target_repo_id = user_repo.full_name

    event_queue: queue.Queue[dict | None] = queue.Queue()

    def _worker() -> None:
        try:
            result = rag_service.ask(
                repository_name=target_repo_name,
                question=request.question,
                repository_id=target_repo_id,
                connected_repo=user_repo,
                authenticated_user_id=user.id,
                db=db,
                history=request.history,
                progress_callback=event_queue.put,
            )
            payload = ChatResponse(
                answer=result["answer"],
                context_used=result["context_used"],
                sources=result["sources"],
                source_details=result.get("source_details"),
                completion_status=result.get("completion_status"),
                citation_status=result.get("citation_status"),
                citation_summary=result.get("citation_summary"),
                profile_evidence=result.get("profile_evidence"),
                profile_evidence_status=result.get("profile_evidence_status"),
                architecture_evidence=result.get("architecture_evidence"),
                architecture_context_used=result.get("architecture_context_used", False),
                architecture_entities=result.get("architecture_entities", []),
            ).model_dump(exclude_none=True)
            event_queue.put({"type": "result", "data": payload})
        except Exception as exc:
            event_queue.put({"type": "error", "detail": str(exc)})
        finally:
            event_queue.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_generator():
        while True:
            item = await asyncio.to_thread(event_queue.get)
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
