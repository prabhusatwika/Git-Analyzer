from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    source: str
    detail: str


class LanguageSummary(BaseModel):
    name: str
    file_count: int
    total_size_bytes: int
    extensions: list[str] = Field(default_factory=list)
    sample_files: list[str] = Field(default_factory=list)


class DetectedTechnology(BaseModel):
    name: str
    category: str
    evidence: list[EvidenceItem] = Field(default_factory=list)


class DependencyEntry(BaseModel):
    name: str
    version: str | None = None
    ecosystem: str
    package_manager: str
    scope: str = "runtime"
    source: str


class EntryPointInfo(BaseModel):
    path: str
    kind: str
    reason: str
    symbol: str | None = None


class DirectoryNode(BaseModel):
    name: str
    path: str
    file_count: int
    directory_count: int
    important_files: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    omitted_file_count: int = 0
    subdirectories: list["DirectoryNode"] = Field(default_factory=list)
    truncated: bool = False


class FileStatistics(BaseModel):
    total_files: int
    total_size_bytes: int
    skipped_files: int
    skipped_reasons: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_extension: dict[str, int] = Field(default_factory=dict)


class ReadmeSummary(BaseModel):
    path: str | None = None
    title: str | None = None
    headings: list[str] = Field(default_factory=list)
    summary: str | None = None


class RepositoryProfile(BaseModel):
    schema_version: str = "1.0"
    repository_id: str
    repository_name: str
    languages: list[LanguageSummary] = Field(default_factory=list)
    frameworks: list[DetectedTechnology] = Field(default_factory=list)
    technologies: list[DetectedTechnology] = Field(default_factory=list)
    databases: list[DetectedTechnology] = Field(default_factory=list)
    dependencies: list[DependencyEntry] = Field(default_factory=list)
    package_managers: list[str] = Field(default_factory=list)
    directory_tree: DirectoryNode
    file_statistics: FileStatistics
    entry_points: list[EntryPointInfo] = Field(default_factory=list)
    configuration_files: list[str] = Field(default_factory=list)
    infrastructure_files: list[str] = Field(default_factory=list)
    database_files: list[str] = Field(default_factory=list)
    documentation_files: list[str] = Field(default_factory=list)
    readme: ReadmeSummary
    warnings: list[str] = Field(default_factory=list)
