import logging
import os
from pathlib import Path
from unittest.mock import patch

from app.core.config import settings
from app.services.parser import file_parser as file_parser_module
from app.services.parser.file_parser import FileParser


def test_supported_programming_and_asset_extensions(tmp_path):
    samples = {
        "main.py": ("source_code", ".py"),
        "app.js": ("source_code", ".js"),
        "App.tsx": ("source_code", ".tsx"),
        "Main.java": ("source_code", ".java"),
        "lib.c": ("source_code", ".c"),
        "engine.cpp": ("source_code", ".cpp"),
        "server.go": ("source_code", ".go"),
        "lib.rs": ("source_code", ".rs"),
        "index.php": ("source_code", ".php"),
        "app.rb": ("source_code", ".rb"),
        "Program.cs": ("source_code", ".cs"),
        "App.kt": ("source_code", ".kt"),
        "App.swift": ("source_code", ".swift"),
        "schema.sql": ("database", ".sql"),
        "index.html": ("frontend_assets", ".html"),
        "styles.css": ("frontend_assets", ".css"),
        "theme.scss": ("frontend_assets", ".scss"),
        "README.md": ("documentation", ".md"),
        "scripts/deploy.sh": ("infrastructure", ".sh"),
        "config/app.json": ("configuration", ".json"),
        "config/app.yaml": ("configuration", ".yaml"),
        "config/app.yml": ("configuration", ".yml"),
        "config/settings.toml": ("configuration", ".toml"),
        "config/alembic.ini": ("configuration", ".ini"),
        "pom.xml": ("configuration", ".xml"),
    }

    for rel_path in samples:
        full = tmp_path / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("// sample content\n", encoding="utf-8")

    parser = FileParser(max_files=100, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    discovery = parser.discover_files(str(tmp_path))

    found = {item.relative_path: item for item in discovery.files}
    assert set(found.keys()) == set(samples.keys())
    for rel_path, (expected_cat, expected_ext) in samples.items():
        assert found[rel_path].category == expected_cat
        assert found[rel_path].extension == expected_ext


def test_configuration_and_infrastructure_special_files_included(tmp_path):
    special_files = {
        "Dockerfile": "infrastructure",
        "Dockerfile.prod": "infrastructure",
        "docker-compose.yml": "infrastructure",
        ".github/workflows/ci.yml": "infrastructure",
        ".env.example": "configuration",
        ".gitignore": "configuration",
        "requirements.txt": "configuration",
        "requirements-dev.txt": "configuration",
        "pyproject.toml": "configuration",
        "package.json": "configuration",
        "tsconfig.json": "configuration",
    }

    for rel_path in special_files:
        full = tmp_path / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("KEY=VALUE\n", encoding="utf-8")

    parser = FileParser(max_files=100, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    discovery = parser.discover_files(str(tmp_path))
    found = {item.relative_path: item.category for item in discovery.files}

    assert found == special_files


def test_secrets_lockfiles_minified_and_binary_files_excluded(tmp_path, caplog):
    (tmp_path / "safe.py").write_text("print('safe')\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("API_URL=http://localhost\n", encoding="utf-8")

    excluded_text_files = [
        ".env",
        ".env.local",
        ".env.production",
        "private.key",
        "cert.pem",
        "keystore.p12",
        "credentials.json",
        "service_account.json",
        "secrets.yaml",
        "id_rsa",
        "package-lock.json",
        "bundle.min.js",
        "styles.min.css",
    ]
    for name in excluded_text_files:
        (tmp_path / name).write_text("SECRET=123\n", encoding="utf-8")

    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    (tmp_path / "binary_masquerade.py").write_bytes(b"print('hi')\x00\x01\x02")
    (tmp_path / "app.sqlite3").write_bytes(b"SQLite format 3\x00")

    parser = FileParser(max_files=100, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    with caplog.at_level(logging.WARNING):
        discovery = parser.discover_files(str(tmp_path))

    rel_paths = [item.relative_path for item in discovery.files]
    assert rel_paths == [".env.example", "safe.py"]
    assert "detected binary NUL bytes" in caplog.text


def test_ignored_directories_are_pruned_before_descent(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    ignored_dirs = [
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".next",
        "dist",
        "build",
        "coverage",
        ".pytest_cache",
        ".mypy_cache",
        "vendor",
    ]
    for dname in ignored_dirs:
        nested = tmp_path / dname / "deep"
        nested.mkdir(parents=True)
        (nested / "ignored.py").write_text("x = 2\n", encoding="utf-8")

    visited_dirs: list[str] = []
    real_walk = os.walk

    def spy_walk(*args, **kwargs):
        for dirpath, dirnames, filenames in real_walk(*args, **kwargs):
            visited_dirs.append(Path(dirpath).name)
            yield dirpath, dirnames, filenames

    parser = FileParser(max_files=100, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    with patch.object(file_parser_module.os, "walk", side_effect=spy_walk):
        files = parser.get_source_files(str(tmp_path))

    assert files == [(tmp_path / "src" / "app.py").resolve()]
    for dname in ignored_dirs:
        assert dname not in visited_dirs
    assert "deep" not in visited_dirs


def test_gitignore_rules_respected_including_negation_and_nested(tmp_path):
    (tmp_path / ".gitignore").write_text(
        "# comment\n"
        "ignored_dir/\n"
        "/rooted.py\n"
        "*.generated.ts\n"
        "*.json\n"
        "!keep.json\n",
        encoding="utf-8",
    )
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "secret.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "rooted.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "rooted.py").write_text("x = 3\n", encoding="utf-8")
    (tmp_path / "sub" / "api.generated.ts").write_text("export {};\n", encoding="utf-8")
    (tmp_path / "sub" / ".gitignore").write_text("local_only.py\n", encoding="utf-8")
    (tmp_path / "sub" / "local_only.py").write_text("x = 4\n", encoding="utf-8")
    (tmp_path / "drop.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "keep.json").write_text("{}\n", encoding="utf-8")

    parser = FileParser(max_files=100, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    discovery = parser.discover_files(str(tmp_path))
    rel_paths = [item.relative_path for item in discovery.files]

    assert rel_paths == [".gitignore", "keep.json", "sub/.gitignore", "sub/rooted.py"]


def test_max_file_size_checked_before_reading_contents(tmp_path, caplog):
    small = tmp_path / "a_small.py"
    big = tmp_path / "b_big.py"
    small.write_text("a = 1\n", encoding="utf-8")
    big.write_text("x = 1\n" * 100, encoding="utf-8")

    parser = FileParser(max_files=100, max_file_size_bytes=50, max_total_bytes=10_000)

    read_calls: list[Path] = []
    real_is_binary = parser.is_binary_file

    def spy_is_binary(path: Path) -> bool:
        read_calls.append(path)
        return real_is_binary(path)

    with patch.object(parser, "is_binary_file", side_effect=spy_is_binary):
        with caplog.at_level(logging.WARNING):
            discovery = parser.discover_files(str(tmp_path))

    assert [f.relative_path for f in discovery.files] == ["a_small.py"]
    assert big.resolve() not in read_calls
    assert "exceeds max_file_size_bytes" in caplog.text
    assert parser.read_file(big) == ""


def test_max_total_bytes_and_max_files_and_deterministic_ordering(tmp_path, caplog):
    (tmp_path / "z_dir").mkdir()
    (tmp_path / "a_dir").mkdir()
    (tmp_path / "z_dir" / "file3.py").write_text("1234567890" * 3, encoding="utf-8")
    (tmp_path / "a_dir" / "file2.py").write_text("1234567890" * 3, encoding="utf-8")
    (tmp_path / "a_dir" / "file1.py").write_text("1234567890" * 3, encoding="utf-8")
    (tmp_path / "b_file.py").write_text("1234567890" * 3, encoding="utf-8")

    budget_parser = FileParser(max_files=10, max_file_size_bytes=100, max_total_bytes=65)
    with caplog.at_level(logging.WARNING):
        budget_res = budget_parser.discover_files(str(tmp_path))

    assert [f.relative_path for f in budget_res.files] == [
        "a_dir/file1.py",
        "a_dir/file2.py",
    ]
    assert "exceed max_total_bytes" in caplog.text

    caplog.clear()
    count_parser = FileParser(max_files=3, max_file_size_bytes=100, max_total_bytes=10_000)
    with caplog.at_level(logging.WARNING):
        count_res = count_parser.discover_files(str(tmp_path))

    assert [f.relative_path for f in count_res.files] == [
        "a_dir/file1.py",
        "a_dir/file2.py",
        "b_file.py",
    ]
    assert "max_files limit (3) reached" in caplog.text


def test_file_parser_defaults_to_settings_limits():
    parser = FileParser()
    assert parser.max_files == settings.INDEX_MAX_FILES
    assert parser.max_file_size_bytes == settings.INDEX_MAX_FILE_SIZE_BYTES
    assert parser.max_total_bytes == settings.INDEX_MAX_TOTAL_BYTES
