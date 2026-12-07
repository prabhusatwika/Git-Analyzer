from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class ConnectRepositoryRequest(BaseModel):
    github_repo_id: int = Field(..., gt=0)
    name: str = Field(..., min_length=1, max_length=255)
    full_name: str = Field(..., min_length=1, max_length=512)
    description: str | None = None
    language: str | None = None
    stars: int = Field(default=0, ge=0)
    forks: int = Field(default=0, ge=0)
    is_private: bool = False
    default_branch: str = Field(default="main", max_length=255)
    html_url: str = Field(..., min_length=1, max_length=512)
    updated_at_github: datetime | None = None


class ConnectedRepositoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    github_repo_id: int
    name: str
    full_name: str
    description: str | None
    language: str | None
    stars: int
    forks: int
    is_private: bool
    default_branch: str
    html_url: str
    updated_at_github: datetime | None
    connected_at: datetime
    is_active: bool = True
    status: str = "ready"
    stage: str | None = "completed"
    progress_pct: int = 100
    error_message: str | None = None
    indexing_started_at: datetime | None = None
    indexing_completed_at: datetime | None = None


class RepositoryStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    repository_id: str
    github_repo_id: int | None = None
    name: str
    full_name: str
    status: str = "ready"
    stage: str | None = "completed"
    progress_pct: int = 100
    error_message: str | None = None
    indexing_started_at: datetime | None = None
    indexing_completed_at: datetime | None = None
    is_active: bool = True


class UserContextHeaders(BaseModel):
    github_user_id: str
    github_username: str
    email: str | None = None


class AnalyzePublicRepositoryRequest(BaseModel):
    url: HttpUrl


class ConnectRepositoryByNameRequest(BaseModel):
    owner: str
    repository: str


class SelectRepositoryRequest(BaseModel):
    repository_id: str
