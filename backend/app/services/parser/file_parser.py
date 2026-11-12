import fnmatch
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

PROGRAMMING_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".java",
    ".c",
    ".h",
    ".cpp",
    ".cc",
    ".cxx",
    ".hpp",
    ".hxx",
    ".hh",
    ".go",
    ".rs",
    ".php",
    ".rb",
    ".cs",
    ".kt",
    ".kts",
    ".swift",
}

CONFIG_EXTENSIONS = {
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".xml",
}

INFRASTRUCTURE_EXTENSIONS = {
    ".sh",
    ".bash",
    ".zsh",
    ".dockerfile",
}

DOCUMENTATION_EXTENSIONS = {
    ".md",
    ".mdx",
}

DATABASE_EXTENSIONS = {
    ".sql",
}

FRONTEND_ASSET_EXTENSIONS = {
    ".html",
    ".htm",
    ".css",
    ".scss",
}

SUPPORTED_EXTENSIONS = (
    PROGRAMMING_EXTENSIONS
    | CONFIG_EXTENSIONS
    | INFRASTRUCTURE_EXTENSIONS
    | DOCUMENTATION_EXTENSIONS
    | DATABASE_EXTENSIONS
    | FRONTEND_ASSET_EXTENSIONS
)

SAFE_ENV_FILENAMES = {
    ".env.example",
    ".env.sample",
    ".env.template",
}

SPECIAL_CONFIG_FILENAMES = SAFE_ENV_FILENAMES | {
    ".gitignore",
    "requirements.txt",
}

SPECIAL_INFRA_FILENAMES = {
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
}

IGNORED_DIRECTORIES = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".next",
    "dist",
    "build",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
    "vendor",
    "target",
    "out",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".cache",
    ".idea",
    ".vscode",
    "htmlcov",
}

EXCLUDED_FILENAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
    "credentials.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "service-account.json",
    "service_account.json",
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
}

EXCLUDED_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".crt",
    ".cer",
    ".der",
    ".csr",
    ".pub",
    ".ppk",
    ".kdbx",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
    ".bin",
    ".dat",
    ".class",
    ".jar",
    ".war",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".mp4",
    ".mp3",
    ".wasm",
    ".map",
    ".lock",
    ".log",
}

MINIFIED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".chunk.js",
)

BINARY_SNIFF_BYTES = 8192


@dataclass(frozen=True)
class ParsedFileInfo:
    path: Path
    relative_path: str
    extension: str
    category: str
    size_bytes: int


@dataclass
class FileDiscoveryResult:
    files: list[ParsedFileInfo] = field(default_factory=list)
    skipped_count: int = 0
    skipped_reasons: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _GitIgnoreRule:
    base_dir: str
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


class _GitIgnoreMatcher:
    def __init__(self):
        self.rules: list[_GitIgnoreRule] = []

    def add_gitignore_file(self, gitignore_path: Path, base_dir: str = "") -> None:
        try:
            lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            negated = False
            if line.startswith("!"):
                negated = True
                line = line[1:].strip()
                if not line:
                    continue

            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")
                if not line:
                    continue

            anchored = line.startswith("/")
            if anchored:
                line = line.lstrip("/")

            if "/" in line:
                anchored = True

            self.rules.append(
                _GitIgnoreRule(
                    base_dir=base_dir,
                    pattern=line,
                    negated=negated,
                    dir_only=dir_only,
                    anchored=anchored,
                )
            )

    @staticmethod
    def _match_pattern(rel_subpath: str, rule: _GitIgnoreRule) -> bool:
        if rule.anchored:
            pattern = rule.pattern
            if pattern.startswith("**/"):
                sub = pattern[3:]
                return (
                    fnmatch.fnmatchcase(rel_subpath, sub)
                    or fnmatch.fnmatchcase(rel_subpath, f"*/{sub}")
                    or any(
                        fnmatch.fnmatchcase(part, sub)
                        for part in rel_subpath.split("/")
                    )
                )
            return fnmatch.fnmatchcase(rel_subpath, pattern)

        basename = rel_subpath.rsplit("/", 1)[-1]
        return fnmatch.fnmatchcase(basename, rule.pattern)

    def is_ignored(self, rel_posix: str, is_dir: bool) -> bool:
        ignored = False
        for rule in self.rules:
            if rule.base_dir:
                prefix = f"{rule.base_dir}/"
                if not rel_posix.startswith(prefix):
                    continue
                subpath = rel_posix[len(prefix) :]
            else:
                subpath = rel_posix

            if rule.dir_only and not is_dir:
                parts = subpath.split("/")[:-1]
                if not any(
                    self._match_pattern(
                        "/".join(parts[: idx + 1]),
                        rule,
                    )
                    for idx in range(len(parts))
                ):
                    continue
                ignored = not rule.negated
                continue

            if self._match_pattern(subpath, rule):
                ignored = not rule.negated

        return ignored


class FileParser:
    def __init__(
        self,
        max_files: int | None = None,
        max_file_size_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ):
        self.max_files = settings.INDEX_MAX_FILES if max_files is None else max_files
        self.max_file_size_bytes = (
            settings.INDEX_MAX_FILE_SIZE_BYTES
            if max_file_size_bytes is None
            else max_file_size_bytes
        )
        self.max_total_bytes = (
            settings.INDEX_MAX_TOTAL_BYTES
            if max_total_bytes is None
            else max_total_bytes
        )

    @staticmethod
    def is_ignored_directory(dir_name: str) -> bool:
        lower_name = dir_name.lower()
        return lower_name in IGNORED_DIRECTORIES or lower_name.endswith(".egg-info")

    @staticmethod
    def is_secret_or_excluded_file(file_path: Path) -> str | None:
        lower_name = file_path.name.lower()
        suffix = file_path.suffix.lower()

        if lower_name == ".env" or (
            lower_name.startswith(".env.") and lower_name not in SAFE_ENV_FILENAMES
        ):
            return "secret or environment file"

        if lower_name in EXCLUDED_FILENAMES:
            return "excluded secret or lockfile"

        if suffix in EXCLUDED_EXTENSIONS:
            return f"excluded extension '{suffix}'"

        if lower_name.endswith(MINIFIED_SUFFIXES):
            return "minified or bundled file"

        if any(
            token in lower_name
            for token in ("secret", "credential", "private_key", "private-key")
        ) and suffix in (CONFIG_EXTENSIONS | {".txt", ".sh", ".env", ""}):
            return "potential secret or credential file"

        return None

    @staticmethod
    def is_supported_file(file_path: Path) -> bool:
        lower_name = file_path.name.lower()
        suffix = file_path.suffix.lower()

        if lower_name in SPECIAL_CONFIG_FILENAMES or lower_name in SPECIAL_INFRA_FILENAMES:
            return True

        if lower_name.startswith("dockerfile.") or (
            lower_name.startswith(("requirements-", "requirements_"))
            and lower_name.endswith(".txt")
        ):
            return True

        return suffix in SUPPORTED_EXTENSIONS

    @staticmethod
    def classify_file(file_path: Path, repository_root: Path | None = None) -> str:
        lower_name = file_path.name.lower()
        suffix = file_path.suffix.lower()
        rel_posix = ""
        if repository_root is not None:
            try:
                rel_posix = file_path.relative_to(repository_root).as_posix().lower()
            except ValueError:
                rel_posix = file_path.name.lower()

        if (
            lower_name in SPECIAL_INFRA_FILENAMES
            or lower_name.startswith("dockerfile.")
            or suffix in INFRASTRUCTURE_EXTENSIONS
            or rel_posix.startswith(".github/workflows/")
        ):
            return "infrastructure"

        if lower_name in SPECIAL_CONFIG_FILENAMES or (
            lower_name.startswith(("requirements-", "requirements_"))
            and lower_name.endswith(".txt")
        ):
            return "configuration"

        if suffix in DATABASE_EXTENSIONS:
            return "database"

        if suffix in FRONTEND_ASSET_EXTENSIONS:
            return "frontend_assets"

        if suffix in DOCUMENTATION_EXTENSIONS:
            return "documentation"

        if suffix in CONFIG_EXTENSIONS:
            return "configuration"

        return "source_code"

    @staticmethod
    def is_binary_file(file_path: Path) -> bool:
        try:
            with open(file_path, "rb") as f:
                sample = f.read(BINARY_SNIFF_BYTES)
            return b"\x00" in sample
        except OSError:
            return True

    @staticmethod
    def _record_skip(
        result: FileDiscoveryResult,
        file_path: Path,
        reason_key: str,
        detail: str,
    ) -> None:
        result.skipped_count += 1
        result.skipped_reasons[reason_key] = result.skipped_reasons.get(reason_key, 0) + 1
        logger.warning("Skipping file %s: %s.", file_path, detail)

    def discover_files(self, repository_path: str) -> FileDiscoveryResult:
        repository = Path(repository_path).resolve()
        result = FileDiscoveryResult()

        if not repository.exists() or not repository.is_dir():
            logger.warning("Repository path not found or not a directory: %s", repository)
            return result

        matcher = _GitIgnoreMatcher()
        seen_paths: set[Path] = set()
        candidates: list[tuple[str, Path]] = []

        for dirpath, dirnames, filenames in os.walk(
            repository,
            topdown=True,
            followlinks=False,
        ):
            current_dir = Path(dirpath)
            rel_dir = (
                ""
                if current_dir == repository
                else current_dir.relative_to(repository).as_posix()
            )

            gitignore_file = current_dir / ".gitignore"
            if gitignore_file.is_file() and not gitignore_file.is_symlink():
                matcher.add_gitignore_file(gitignore_file, base_dir=rel_dir)

            pruned_dirs: list[str] = []
            for dname in sorted(dirnames):
                full_dir = current_dir / dname
                if full_dir.is_symlink():
                    continue
                if self.is_ignored_directory(dname):
                    continue
                candidate_rel_dir = f"{rel_dir}/{dname}" if rel_dir else dname
                if matcher.is_ignored(candidate_rel_dir, is_dir=True):
                    continue
                pruned_dirs.append(dname)
            dirnames[:] = pruned_dirs

            for fname in sorted(filenames):
                file_path = current_dir / fname
                if file_path.is_symlink():
                    continue

                resolved_file = file_path.resolve()
                if resolved_file in seen_paths:
                    continue
                seen_paths.add(resolved_file)

                rel_posix = (
                    f"{rel_dir}/{fname}" if rel_dir else fname
                )

                if matcher.is_ignored(rel_posix, is_dir=False):
                    self._record_skip(result, file_path, "gitignore", "ignored by .gitignore")
                    continue

                excluded_reason = self.is_secret_or_excluded_file(file_path)
                if excluded_reason is not None:
                    self._record_skip(result, file_path, "excluded", excluded_reason)
                    continue

                if not self.is_supported_file(file_path):
                    continue

                candidates.append((rel_posix, resolved_file))

        candidates.sort(key=lambda item: item[0])

        total_bytes = 0
        for rel_posix, file_path in candidates:
            if self.max_files > 0 and len(result.files) >= self.max_files:
                self._record_skip(
                    result,
                    file_path,
                    "max_files",
                    f"max_files limit ({self.max_files}) reached",
                )
                continue

            try:
                file_size = file_path.stat().st_size
            except OSError as exc:
                self._record_skip(
                    result,
                    file_path,
                    "stat_error",
                    f"unable to read file size ({exc})",
                )
                continue

            if self.max_file_size_bytes > 0 and file_size > self.max_file_size_bytes:
                self._record_skip(
                    result,
                    file_path,
                    "max_file_size",
                    (
                        f"file size {file_size} bytes exceeds "
                        f"max_file_size_bytes ({self.max_file_size_bytes})"
                    ),
                )
                continue

            if self.max_total_bytes > 0 and total_bytes + file_size > self.max_total_bytes:
                self._record_skip(
                    result,
                    file_path,
                    "max_total_bytes",
                    (
                        f"adding {file_size} bytes would exceed "
                        f"max_total_bytes ({self.max_total_bytes})"
                    ),
                )
                continue

            if self.is_binary_file(file_path):
                self._record_skip(result, file_path, "binary", "detected binary NUL bytes")
                continue

            result.files.append(
                ParsedFileInfo(
                    path=file_path,
                    relative_path=rel_posix,
                    extension=file_path.suffix.lower(),
                    category=self.classify_file(file_path, repository_root=repository),
                    size_bytes=file_size,
                )
            )
            total_bytes += file_size

        logger.info(
            "Discovered %d eligible files in %s (%d skipped).",
            len(result.files),
            repository.name,
            result.skipped_count,
        )
        return result

    def get_source_files(self, repository_path: str) -> list[Path]:
        return [info.path for info in self.discover_files(repository_path).files]

    def read_file(self, file_path: Path) -> str:
        try:
            if (
                self.max_file_size_bytes > 0
                and file_path.stat().st_size > self.max_file_size_bytes
            ):
                logger.warning(
                    "Skipping file read for %s: file exceeds max_file_size_bytes (%d).",
                    file_path,
                    self.max_file_size_bytes,
                )
                return ""
            if self.is_binary_file(file_path):
                logger.warning("Skipping file read for %s: binary content detected.", file_path)
                return ""
            return file_path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except Exception as exc:
            logger.warning("Failed to read file %s: %s", file_path, exc)
            return ""
