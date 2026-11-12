from fastapi import APIRouter

from app.schemas.github_repository import PublicRepositoryRequest
from app.services.github.github_service import GitHubService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.repository.clone_service import CloneService
from app.services.repository.current_repository_service import CurrentRepositoryService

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
):
    # Get repository details from GitHub
    repository = github_service.get_public_repository(request.url)

    # Clone repository
    local_path = clone_service.clone_repository(
        clone_url=repository.clone_url,
        repository_name=repository.name,
    )

    # Index repository into Chroma and generate repository profile
    indexing_result = indexing_service.index_repository(
        local_path,
        repository_id=repository.full_name,
    )

    # Save current repository
    current_repository_service.save(repository)

    return {
        "repository": repository,
        "local_path": local_path,
        "indexing": indexing_result,
    }


@router.get("/current")
async def get_current_repository():
    return current_repository_service.load()


@router.get("/current/profile")
async def get_current_repository_profile():
    repository = current_repository_service.load()
    if repository is None:
        return None

    repo_id = repository.get("full_name") or repository["name"]
    profile = indexing_service.get_repository_profile(repo_id)
    if profile is None and repo_id != repository["name"]:
        profile = indexing_service.get_repository_profile(repository["name"])
    return profile


@router.delete("/current")
async def delete_current_repository():

    repository = current_repository_service.load()

    if repository is None:
        return {"success": False, "message": "No repository connected."}

    repository_name = repository["name"]
    repository_id = repository.get("full_name") or repository_name

    indexing_service.delete_repository_embeddings(
        repository_name,
        repository_id=repository_id,
    )
    indexing_service.delete_repository_bm25_index(repository_id)
    indexing_service.delete_repository_profile(repository_id)
    if repository_id != repository_name:
        indexing_service.delete_repository_bm25_index(repository_name)
        indexing_service.delete_repository_profile(repository_name)

    clone_service.delete_repository(repository_name)

    current_repository_service.clear()

    return {"success": True, "message": "Repository disconnected."}
