import re
from urllib.parse import urlparse

import requests

from app.core.constants import (
    GITHUB_API_BASE_URL,
    GITHUB_REPOSITORY_API,
    REQUEST_TIMEOUT,
)
from app.schemas.github_repository import RepositoryResponse

SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]+$")
ALLOWED_GITHUB_HOSTS = {"github.com", "www.github.com"}


class GitHubService:
    """
    Service for communicating with the GitHub REST API.
    """

    def parse_repository_url(self, url: str) -> tuple[str, str]:
        """
        Converts:
        https://github.com/vercel/next.js

        Into:
        ("vercel", "next.js")
        """
        if not url or not isinstance(url, str):
            raise ValueError("Invalid GitHub repository URL.")

        url_str = url.strip()
        parsed = urlparse(url_str)

        # Allow localhost / 127.0.0.1 in tests
        is_local = parsed.hostname in {"localhost", "127.0.0.1"}
        if parsed.hostname and not is_local and parsed.hostname not in ALLOWED_GITHUB_HOSTS:
            raise ValueError(
                f"Untrusted repository host: {parsed.hostname}. Only github.com is supported."
            )

        path_parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(path_parts) < 2:
            raise ValueError("Invalid GitHub repository URL: missing owner or repository name.")

        owner = path_parts[-2]
        repo = path_parts[-1]
        if repo.endswith(".git"):
            repo = repo[:-4]

        if not SAFE_NAME_RE.match(owner) or not SAFE_NAME_RE.match(repo):
            raise ValueError("Invalid characters in repository owner or name.")

        if owner in {".", ".."} or repo in {".", ".."}:
            raise ValueError("Invalid repository path.")

        return owner, repo

    def get_public_repository(
        self, url: str, auth_token: str | None = None
    ) -> RepositoryResponse:
        """
        Fetch metadata for a public or private GitHub repository.
        Pass auth_token to authenticate with GitHub API for private repository access.
        """
        owner, repo = self.parse_repository_url(url)

        api_url = f"{GITHUB_API_BASE_URL}{GITHUB_REPOSITORY_API}/{owner}/{repo}"

        headers = {
            "Accept": "application/vnd.github+json",
        }
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"

        response = requests.get(
            api_url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code == 401:
            raise ValueError("GitHub authentication failed: invalid or expired token.")
        if response.status_code == 403:
            raise ValueError("GitHub access forbidden: check permissions or API rate limits.")
        if response.status_code == 404:
            raise ValueError(
                "Repository not found on GitHub, or access denied for private repository."
            )

        response.raise_for_status()

        data = response.json()

        visibility = data.get("visibility")
        if not visibility:
            visibility = "private" if data.get("private") else "public"

        return RepositoryResponse(
            github_id=data["id"],
            name=data["name"],
            full_name=data["full_name"],
            owner=data["owner"]["login"],
            description=data.get("description"),
            language=data.get("language"),
            stars=data["stargazers_count"],
            forks=data["forks_count"],
            open_issues=data["open_issues_count"],
            default_branch=data["default_branch"],
            visibility=visibility,
            clone_url=data["clone_url"],
            html_url=data["html_url"],
            updated_at=data.get("updated_at"),
        )

    get_repository = get_public_repository
