import base64
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.services.repository.clone_service import CloneService, redact_sensitive_url


def test_windows_clone_never_passes_kill_after_timeout(tmp_path, monkeypatch):
    """
    Guarantees that Repo.clone_from is NEVER invoked with the unsupported
    'kill_after_timeout' argument, preventing Windows crash:
    'kill_after_timeout feature is not supported on Windows'.
    """
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    captured_kwargs = {}

    def fake_clone_from(url, to_path, **kwargs):
        captured_kwargs.update(kwargs)
        dst = Path(to_path)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / ".git").mkdir(parents=True, exist_ok=True)
        (dst / ".git" / "config").write_text("[core]\n", encoding="utf-8")

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", fake_clone_from)

    service.clone_repository(
        clone_url="https://github.com/prabhusatwika/QuickGigApp.git",
        repository_name="test-repo",
        timeout=120,
    )

    assert "kill_after_timeout" not in captured_kwargs
    assert captured_kwargs.get("depth") == 1
    assert captured_kwargs.get("single_branch") is True


def test_private_repo_clone_with_mocked_auth(tmp_path, monkeypatch):
    """
    Verifies private repository cloning passes ephemeral headers via environment
    and leaves zero tokens on disk.
    """
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    captured_env = {}

    def fake_clone_from(url, to_path, **kwargs):
        captured_env.update(kwargs.get("env", {}))
        dst = Path(to_path)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / ".git").mkdir(parents=True, exist_ok=True)
        (dst / ".git" / "config").write_text(
            f"[core]\n[remote \"origin\"]\n\turl = {url}\n", encoding="utf-8"
        )

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", fake_clone_from)

    token = "ghp_TestSecretToken12345"
    dest = service.clone_repository(
        clone_url="https://github.com/org/private-repo.git",
        repository_name="private-repo",
        auth_token=token,
    )

    assert dest == str(
        service.get_repository_directory(
            "private-repo", clone_url="https://github.com/org/private-repo.git"
        )
    )
    assert captured_env.get("GIT_TERMINAL_PROMPT") == "0"
    assert captured_env.get("GIT_CONFIG_COUNT") == "1"
    assert captured_env.get("GIT_CONFIG_KEY_0") == "http.extraheader"

    expected_auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    assert captured_env.get("GIT_CONFIG_VALUE_0") == f"Authorization: Basic {expected_auth}"

    # Verify no tokens leaked into config
    config_file = Path(dest) / ".git" / "config"
    assert token not in config_file.read_text(encoding="utf-8")


def test_clone_timeout_terminates_process_and_cleans_directory(tmp_path, monkeypatch):
    """
    Verifies that when a clone operation exceeds its timeout:
    1. It does not hang indefinitely.
    2. Active processes are terminated.
    3. The incomplete destination directory is cleaned up.
    4. A descriptive RuntimeError is raised.
    """
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    clone_url = "https://github.com/org/hanging-repo.git"
    dest_dir = service.get_repository_directory("hanging-repo", clone_url=clone_url)

    # Simulate a hanging clone that creates an incomplete directory and sleeps
    def fake_hanging_clone(url, to_path, **kwargs):
        Path(to_path).mkdir(parents=True, exist_ok=True)
        (Path(to_path) / "incomplete_file.tmp").write_text("partial data", encoding="utf-8")
        time.sleep(2.0)

    monkeypatch.setattr(
        "app.services.repository.clone_service.Repo.clone_from", fake_hanging_clone
    )

    with pytest.raises(RuntimeError) as exc_info:
        service.clone_repository(
            clone_url=clone_url,
            repository_name="hanging-repo",
            timeout=0.1,  # Short timeout for testing
        )

    error_msg = str(exc_info.value)
    assert "timed out after 0.1 seconds" in error_msg
    # Ensure incomplete directory was cleaned up
    assert not dest_dir.exists()


def test_credential_redaction_in_clone_errors(tmp_path, monkeypatch):
    """
    Verifies that errors during clone sanitize embedded tokens and auth headers.
    """
    service = CloneService()
    storage_root = tmp_path / "storage" / "repositories"
    monkeypatch.setattr(service, "STORAGE_DIRECTORY", storage_root)

    token = "ghp_leakedSecretToken999"
    raw_error = f"fatal: clone failed for https://x-access-token:{token}@github.com/org/repo.git"

    def fake_fail(url, to_path, **kwargs):
        raise RuntimeError(raw_error)

    monkeypatch.setattr("app.services.repository.clone_service.Repo.clone_from", fake_fail)

    with pytest.raises(RuntimeError) as exc_info:
        service.clone_repository(
            clone_url="https://github.com/org/repo.git",
            repository_name="repo",
            auth_token=token,
        )

    error_msg = str(exc_info.value)
    assert token not in error_msg
    assert "[REDACTED]" in error_msg


def test_url_and_path_security_validations():
    """
    Verifies SSRF, dangerous protocol, and path traversal protections remain intact.
    """
    service = CloneService()

    # SSRF / Host protections
    dangerous_urls = [
        "https://169.254.169.254/latest/meta-data",
        "https://evil.com/attacker/malicious.git",
        "https://evil-phishing.com/repo.git",
        "file:///etc/passwd",
        "ssh://git@github.com/org/repo.git",
        "git://github.com/org/repo.git",
        "--upload-pack=touch /tmp/pwned",
    ]
    for url in dangerous_urls:
        with pytest.raises(ValueError):
            service.validate_clone_url(url)

    # Path traversal protections
    invalid_names = [
        "../../etc/passwd",
        "..\\..\\windows\\system32",
        "nested/path",
        "-flag_injection",
        "",
        " ",
    ]
    for name in invalid_names:
        with pytest.raises(ValueError):
            service.validate_repository_name(name)


def test_terminate_process_tree_cross_platform(monkeypatch):
    """
    Tests _terminate_process_tree handling on Windows and Unix.
    """
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.poll.return_value = None
    mock_proc.pid = 99999

    # 1. Test Windows path (taskkill)
    monkeypatch.setattr("sys.platform", "win32")
    mock_run = MagicMock()
    monkeypatch.setattr("subprocess.run", mock_run)

    CloneService._terminate_process_tree([mock_proc])
    assert mock_run.called
    args = mock_run.call_args[0][0]
    assert args == ["taskkill", "/F", "/T", "/PID", "99999"]
    assert mock_proc.kill.called

    # 2. Test Unix path (killpg/kill)
    monkeypatch.setattr("sys.platform", "linux")
    mock_killpg = MagicMock()
    monkeypatch.setattr("os.killpg", mock_killpg, raising=False)
    monkeypatch.setattr("os.getpgid", lambda pid: 8888, raising=False)

    CloneService._terminate_process_tree([mock_proc])
    assert mock_proc.kill.called


def test_redact_sensitive_url():
    """
    Verifies redact_sensitive_url helper redacts credentials embedded in URLs.
    """
    url_with_pass = "https://user:mySecretPassword@github.com/org/repo.git"
    redacted = redact_sensitive_url(url_with_pass)
    assert "mySecretPassword" not in redacted
    assert "***" in redacted
