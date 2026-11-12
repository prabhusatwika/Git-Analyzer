from types import SimpleNamespace
from unittest.mock import MagicMock

from app.services.github import github_service
from app.services.github.github_service import GitHubService
from app.services.repository.current_repository_service import CurrentRepositoryService


def test_github_service_includes_updated_at(monkeypatch):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "id": 123,
        "name": "demo",
        "full_name": "octocat/demo",
        "owner": {"login": "octocat"},
        "description": "Demo repo",
        "language": "Python",
        "stargazers_count": 5,
        "forks_count": 1,
        "open_issues_count": 0,
        "default_branch": "main",
        "visibility": "public",
        "clone_url": "https://github.com/octocat/demo.git",
        "html_url": "https://github.com/octocat/demo",
        "updated_at": "2026-10-01T12:00:00Z",
    }
    monkeypatch.setattr(github_service.requests, "get", MagicMock(return_value=mock_response))

    repo = GitHubService().get_public_repository("https://github.com/octocat/demo")
    assert repo.updated_at == "2026-10-01T12:00:00Z"


def test_current_repository_service_persists_updated_at(tmp_path, monkeypatch):
    state_file = tmp_path / "current_repository.json"
    monkeypatch.setattr(CurrentRepositoryService, "FILE", state_file)

    mock_repo = SimpleNamespace(
        github_id=123,
        name="demo",
        full_name="octocat/demo",
        owner="octocat",
        description="Demo",
        language="Python",
        stars=5,
        forks=1,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/octocat/demo",
        updated_at="2026-10-01T12:00:00Z",
    )

    service = CurrentRepositoryService()
    service.save(mock_repo)
    loaded = service.load()

    assert loaded["full_name"] == "octocat/demo"
    assert loaded["updated_at"] == "2026-10-01T12:00:00Z"
