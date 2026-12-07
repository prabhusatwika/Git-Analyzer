import base64
import configparser
import hashlib
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import git.cmd
from git import InvalidGitRepositoryError, Repo

from app.core.config import settings

logger = logging.getLogger(__name__)

# Valid repository name pattern (GitHub allows alphanumeric, hyphens, underscores, dots)
SAFE_REPO_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]+$")
# Valid GitHub repo path pattern (/owner/repo or /owner/repo.git)
SAFE_GITHUB_PATH_RE = re.compile(r"^/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+(?:\.git)?/?$")
# Trusted GitHub hosts
ALLOWED_HOSTS = {"github.com", "www.github.com"}

# Thread-local storage to track Popen instances during git operations across worker threads
_local_clone_context = threading.local()
_orig_safer_popen = getattr(git.cmd, "safer_popen", None)


def _tracking_safer_popen(*args, **kwargs):
    proc = _orig_safer_popen(*args, **kwargs)
    try:
        procs = getattr(_local_clone_context, "procs", None)
        if procs is not None:
            procs.append(proc)
    except Exception:
        pass
    return proc


if _orig_safer_popen is not None and getattr(git.cmd, "safer_popen", None) != _tracking_safer_popen:
    git.cmd.safer_popen = _tracking_safer_popen


def remove_readonly(func, path, exc_info):
    """
    Windows marks some Git files as read-only.
    This function removes the read-only attribute
    and retries the delete operation.
    """
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception as exc:
        logger.warning("remove_readonly failed for %s: %s", path, exc)


def redact_sensitive_url(url: str) -> str:
    """Redacts passwords or tokens embedded in a URL string."""
    try:
        parsed = urlparse(url)
        if parsed.password:
            netloc = f"{parsed.username}:***@{parsed.hostname}"
            if parsed.port:
                netloc += f":{parsed.port}"
            return parsed._replace(netloc=netloc).geturl()
    except Exception:
        pass
    return url


def repository_storage_path(
    storage_root: str | Path,
    repository_name: str,
    identity_key: str,
) -> Path:
    """Build a contained, collision-resistant checkout path from stable identity."""
    clean_name = repository_name.strip() if isinstance(repository_name, str) else ""
    if (
        not clean_name
        or clean_name.startswith("-")
        or "/" in clean_name
        or "\\" in clean_name
        or ".." in clean_name
        or not SAFE_REPO_NAME_RE.match(clean_name)
    ):
        raise ValueError("Invalid repository name for clone storage path.")
    if not identity_key or not identity_key.strip():
        raise ValueError("A stable repository storage identity is required.")

    root = Path(storage_root).resolve()
    digest = hashlib.sha256(identity_key.strip().casefold().encode("utf-8")).hexdigest()
    destination = (root / f"repo-{digest}").resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError("Repository path resolves outside clone storage.") from exc
    if destination == root:
        raise ValueError("Repository destination cannot be the root storage directory.")
    return destination


class CloneService:
    STORAGE_DIRECTORY = Path("storage/repositories")

    def validate_repository_name(self, repository_name: str) -> str:
        """
        Validates repository name against directory traversal and command injection.
        """
        if not repository_name or not isinstance(repository_name, str):
            raise ValueError("Repository name must be a non-empty string.")

        clean_name = repository_name.strip()
        if clean_name.startswith("-"):
            raise ValueError(f"Repository name cannot start with a dash: {clean_name}")

        if "/" in clean_name or "\\" in clean_name or ".." in clean_name:
            raise ValueError(f"Path traversal detected in repository name: {clean_name}")

        if not SAFE_REPO_NAME_RE.match(clean_name):
            raise ValueError(f"Invalid characters in repository name: {clean_name}")

        return clean_name

    @staticmethod
    def _remote_identity(url: str) -> tuple[str, str] | None:
        """Normalize a trusted remote without credentials, query, or fragment data."""
        try:
            parsed = urlparse(url.strip())
            host = (parsed.hostname or "").lower()
            if host in ALLOWED_HOSTS:
                if parsed.scheme != "https":
                    return None
            elif host in {"localhost", "127.0.0.1"}:
                if parsed.scheme not in {"http", "https"}:
                    return None
            else:
                return None
            path = parsed.path.rstrip("/")
            if path.lower().endswith(".git"):
                path = path[:-4]
            return ("github.com" if host in ALLOWED_HOSTS else host, path.casefold())
        except (AttributeError, TypeError, ValueError):
            return None

    def get_repository_directory(
        self,
        repository_name: str,
        *,
        storage_identity: str | int | None = None,
        clone_url: str | None = None,
    ) -> Path:
        """Resolve a checkout path from immutable identity, or canonical remote as fallback."""
        validated_name = self.validate_repository_name(repository_name)
        if storage_identity is not None:
            identity = str(storage_identity).strip()
            if isinstance(storage_identity, bool) or not identity:
                raise ValueError("Repository storage identity must be non-empty.")
            identity_key = f"github-repository-id:{identity.casefold()}"
        elif clone_url is not None:
            validated_url = self.validate_clone_url(clone_url)
            remote_identity = self._remote_identity(validated_url)
            if remote_identity is None:
                raise ValueError("Could not derive a stable identity from the clone URL.")
            identity_key = f"remote:{remote_identity[0]}:{remote_identity[1]}"
        else:
            raise ValueError("A stable repository storage identity is required.")

        return repository_storage_path(
            self.STORAGE_DIRECTORY,
            validated_name,
            identity_key,
        )

    def checkout_matches_remote(self, checkout_path: str | Path, expected_url: str) -> bool:
        """Return whether an existing checkout's origin is the requested remote."""
        expected_identity = self._remote_identity(expected_url)
        if expected_identity is None:
            return False
        try:
            git_metadata = Path(checkout_path) / ".git"
            config_path = git_metadata / "config" if git_metadata.is_dir() else None
            if config_path is None or not config_path.is_file():
                repo = Repo(str(checkout_path))
                origins = [remote.url for remote in repo.remotes if remote.name == "origin"]
            else:
                config = configparser.ConfigParser(interpolation=None)
                config.read(config_path, encoding="utf-8")
                origin_section = 'remote "origin"'
                origins = [config.get(origin_section, "url")] if config.has_option(
                    origin_section, "url"
                ) else []
        except Exception:
            return False
        return any(self._remote_identity(remote) == expected_identity for remote in origins)

    def _remove_destination(self, destination: Path, repository_name: str) -> None:
        if not destination.exists():
            return
        for attempt in range(3):
            try:
                shutil.rmtree(destination, onerror=remove_readonly)
                logger.info(
                    "Deleted repository checkout for '%s': %s",
                    repository_name,
                    destination,
                )
                return
            except PermissionError:
                logger.warning(
                    "Repository checkout for '%s' is locked. Retrying (%d/3)...",
                    repository_name,
                    attempt + 1,
                )
                time.sleep(1)
        raise RuntimeError(
            f"Unable to delete repository checkout for '{repository_name}'. "
            "It is still being used by another process."
        )

    def validate_clone_url(self, clone_url: str) -> str:
        """
        Validates clone URL against SSRF, command injection, and untrusted protocols.
        Restricts clone sources strictly to trusted GitHub HTTPS endpoints.
        """
        if not clone_url or not isinstance(clone_url, str):
            raise ValueError("Clone URL must be a non-empty string.")

        url_str = clone_url.strip()

        # Disallow command injection flags (e.g. --upload-pack, --config)
        if url_str.startswith("-"):
            raise ValueError("Malformed clone URL: cannot begin with command flags.")

        # Disallow dangerous protocols
        lower_url = url_str.lower()
        for forbidden in ["file://", "ssh://", "git://", "ext::", "fd::"]:
            if lower_url.startswith(forbidden):
                raise ValueError(f"Forbidden clone protocol: {forbidden}")

        try:
            parsed = urlparse(url_str)
        except Exception as exc:
            raise ValueError(f"Malformed clone URL: {exc}")

        # Allow http only for local test endpoints (localhost / 127.0.0.1)
        is_local_test = (
            parsed.hostname in {"localhost", "127.0.0.1"}
            and parsed.scheme in {"http", "https"}
        )
        is_trusted_github = parsed.hostname in ALLOWED_HOSTS and parsed.scheme == "https"

        if not (is_trusted_github or is_local_test):
            raise ValueError(
                f"Untrusted clone host '{parsed.hostname}' or insecure scheme '{parsed.scheme}'. "
                "Only GitHub HTTPS endpoints (https://github.com/...) are permitted."
            )

        if not is_local_test and not SAFE_GITHUB_PATH_RE.match(parsed.path):
            raise ValueError(f"Invalid GitHub repository path in clone URL: {parsed.path}")

        return url_str

    def clone_repository(
        self,
        clone_url: str,
        repository_name: str,
        auth_token: str | None = None,
        timeout: int | None = None,
        storage_identity: str | int | None = None,
    ) -> str:
        validated_name = self.validate_repository_name(repository_name)
        validated_url = self.validate_clone_url(clone_url)
        destination = self.get_repository_directory(
            validated_name,
            storage_identity=storage_identity,
            clone_url=validated_url if storage_identity is None else None,
        )
        clone_timeout = (
            getattr(settings, "CLONE_TIMEOUT_SECONDS", 120) if timeout is None else timeout
        )

        safe_log_url = redact_sensitive_url(validated_url)
        logger.info(
            "Cloning repository '%s' from %s to %s (timeout=%ds)",
            validated_name,
            safe_log_url,
            destination,
            clone_timeout,
        )

        destination.parent.mkdir(parents=True, exist_ok=True)

        reused_checkout = False
        if destination.exists():
            # Validate existing directory has a healthy .git repo
            if not (destination / ".git").exists():
                logger.warning(
                    "Found incomplete directory '%s' without .git; removing before clone.",
                    validated_name,
                )
                self._remove_destination(destination, validated_name)
            else:
                try:
                    Repo(str(destination))
                except (InvalidGitRepositoryError, Exception) as git_err:
                    logger.warning(
                        "Found corrupt repository directory '%s' (%s); removing before clone.",
                        validated_name,
                        git_err,
                    )
                    self._remove_destination(destination, validated_name)
                else:
                    if not self.checkout_matches_remote(destination, validated_url):
                        raise RuntimeError(
                            f"Existing checkout for '{validated_name}' has a mismatched or "
                            "missing Git origin; refusing to reuse it."
                        )
                    reused_checkout = True

        if not destination.exists():
            env = os.environ.copy()
            env["GIT_TERMINAL_PROMPT"] = "0"
            auth_header = None
            if auth_token:
                b64_creds = base64.b64encode(f"x-access-token:{auth_token}".encode()).decode()
                auth_header = f"Authorization: Basic {b64_creds}"
                env["GIT_CONFIG_COUNT"] = "1"
                env["GIT_CONFIG_KEY_0"] = "http.extraheader"
                env["GIT_CONFIG_VALUE_0"] = auth_header

            start_t = time.perf_counter()
            try:
                self._execute_clone_with_timeout(
                    url=str(validated_url),
                    to_path=destination,
                    env=env,
                    timeout=clone_timeout,
                )
            except Exception as exc:
                if destination.exists():
                    self._remove_destination(destination, validated_name)
                err_msg = str(exc)
                if auth_token:
                    err_msg = err_msg.replace(auth_token, "[REDACTED]")
                if auth_header:
                    err_msg = err_msg.replace(auth_header, "[REDACTED]")
                logger.error("Clone failed for %s: %s", validated_name, err_msg)
                raise RuntimeError(
                    f"Failed to clone repository '{validated_name}': {err_msg}"
                ) from None

            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            logger.info("Shallow clone of '%s' completed in %.2f ms", validated_name, elapsed_ms)

            # Security verification: Ensure tokens are NEVER persisted in .git/config
            git_config_path = destination / ".git" / "config"
            if git_config_path.exists():
                config_content = git_config_path.read_text(encoding="utf-8", errors="ignore")
                if auth_token and auth_token in config_content:
                    self._remove_destination(destination, validated_name)
                    raise RuntimeError(
                        "Security violation: authentication token was written to .git/config"
                    )
                if "x-access-token" in config_content.lower():
                    self._remove_destination(destination, validated_name)
                    raise RuntimeError(
                        "Security violation: access credentials written to .git/config"
                    )

        if reused_checkout and not self.checkout_matches_remote(destination, validated_url):
            raise RuntimeError(
                f"Existing checkout for '{validated_name}' changed remote during reuse."
            )
        return str(destination)

    def _execute_clone_with_timeout(
        self,
        url: str,
        to_path: Path,
        env: dict[str, str],
        timeout: float,
    ) -> None:
        """
        Executes Repo.clone_from with cross-platform timeout enforcement and process cleanup.
        Never passes unsupported 'kill_after_timeout' to GitPython on Windows.
        Terminates the process tree if the timeout expires.
        """
        procs: list[subprocess.Popen] = []
        done = threading.Event()
        exc_holder: list[Exception] = []

        def worker():
            _local_clone_context.procs = procs
            try:
                Repo.clone_from(
                    url,
                    str(to_path),
                    depth=1,
                    single_branch=True,
                    env=env,
                )
            except Exception as e:
                exc_holder.append(e)
            finally:
                done.set()

        thread = threading.Thread(target=worker, daemon=True, name="git-clone-worker")
        thread.start()

        completed = done.wait(timeout=max(0.1, float(timeout)))
        if not completed:
            self._terminate_process_tree(procs)
            thread.join(timeout=5.0)
            raise TimeoutError(f"Clone operation timed out after {timeout} seconds.")

        if exc_holder:
            raise exc_holder[0]

    @staticmethod
    def _terminate_process_tree(procs: list[subprocess.Popen]) -> None:
        """
        Terminates the spawned git process and its entire child process tree.
        On Windows, invokes 'taskkill /F /T /PID' to guarantee termination of child processes
        such as git-remote-https.exe.
        On Unix, terminates the process group.
        """
        for p in procs:
            if p is None or p.poll() is not None:
                continue
            try:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    sig = getattr(signal, "SIGKILL", signal.SIGTERM)
                    try:
                        os.killpg(os.getpgid(p.pid), sig)
                    except (OSError, AttributeError):
                        p.kill()
            except Exception as e:
                logger.warning("Failed terminating process %s: %s", getattr(p, "pid", None), e)
            finally:
                try:
                    p.kill()
                except Exception:
                    pass
                try:
                    p.wait(timeout=2.0)
                except Exception:
                    pass

    def delete_repository(
        self,
        repository_name: str,
        *,
        storage_identity: str | int,
    ):
        validated_name = self.validate_repository_name(repository_name)
        destination = self.get_repository_directory(
            validated_name,
            storage_identity=storage_identity,
        )
        self._remove_destination(destination, validated_name)
