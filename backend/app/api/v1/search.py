from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import get_authenticated_user
from app.core.database import get_db
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.schemas.search import SearchRequest, SearchResponse, SearchResult
from app.services.search.hybrid_search_service import HybridSearchService

router = APIRouter(
    prefix="/search",
    tags=["Semantic Search"],
)

service = HybridSearchService()


@router.get("/")
async def search_health():
    return {"message": "Search API is working"}


@router.post(
    "",
    response_model=SearchResponse,
)
async def semantic_search(
    request: SearchRequest,
    user: User = Depends(get_authenticated_user),
    db: Session = Depends(get_db),
):
    requested_name = request.repository_name.strip().rstrip("/")
    repository_query = db.query(ConnectedRepository).filter(ConnectedRepository.user_id == user.id)
    if "/" in requested_name:
        repository_matches = repository_query.filter(
            ConnectedRepository.full_name == requested_name
        ).all()
    else:
        repository_matches = repository_query.filter(
            ConnectedRepository.name == requested_name
        ).all()

    if len(repository_matches) != 1:
        # Do not reveal whether a repository exists for another tenant.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Repository not found.",
        )

    repository = repository_matches[0]
    # Index metadata uses the canonical owner/repository name as repository_id.
    # Derive it from the authorized database record; never use caller input for retrieval.
    repository_id = repository.full_name
    result = service.search(
        repository_name=repository.full_name,
        query=request.query,
        repository_id=repository_id,
    )

    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    response = []
    for doc, meta, dist in zip(docs, metas, distances):
        if not isinstance(meta, dict) or meta.get("repository_id") != repository_id:
            continue
        response.append(
            SearchResult(
                file_path=meta.get("file_path", ""),
                language=meta.get("language", ""),
                content=doc,
                distance=dist,
            )
        )

    return SearchResponse(results=response)
