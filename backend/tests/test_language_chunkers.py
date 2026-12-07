import logging
from pathlib import Path

from app.services.chunking.chunk_service import ChunkService

REQUIRED_METADATA_KEYS = {
    "id",
    "repository_id",
    "file_path",
    "relative_path",
    "file_name",
    "file_extension",
    "extension",
    "file_category",
    "category",
    "language",
    "start_line",
    "end_line",
    "chunk_index",
    "chunk_type",
    "symbol_name",
    "content",
}


def _assert_exact_line_ranges(content: str, chunks: list[dict], expected_rel_path: str) -> None:
    source_lines = content.replace("\r\n", "\n").replace("\r", "\n")
    if source_lines.endswith("\n"):
        source_lines = source_lines[:-1]
    line_list = source_lines.split("\n")

    assert chunks, f"Expected non-empty chunks for {expected_rel_path}"
    for expected_idx, chunk in enumerate(chunks):
        assert REQUIRED_METADATA_KEYS.issubset(chunk.keys())
        assert chunk["file_path"] == expected_rel_path
        assert chunk["relative_path"] == expected_rel_path
        assert chunk["chunk_index"] == expected_idx
        start = chunk["start_line"]
        end = chunk["end_line"]
        assert isinstance(start, int) and isinstance(end, int)
        assert 1 <= start <= end <= len(line_list)
        assert chunk["content"] == "\n".join(line_list[start - 1 : end])


def test_python_ast_chunking_preserves_decorators_classes_and_splits_large_class(tmp_path):
    py_content = (
        '"""Service helpers module."""\n'
        "\n"
        "import json\n"
        "from pathlib import Path\n"
        "\n"
        "MAX_ITEMS = 50\n"
        "\n"
        "@route('/health')\n"
        "async def health_check() -> dict:\n"
        "    return {'ok': True}\n"
        "\n"
        "class SmallBox:\n"
        "    def value(self) -> int:\n"
        "        return 1\n"
        "\n"
        "class LargeProcessor:\n"
        "    '''Processes items step by step.'''\n"
        "    DEFAULT_MODE = 'fast'\n"
        "\n"
        "    def first_step(self, payload: list[str]) -> list[str]:\n"
        + "".join(f"        item_{i} = 'val_{i}'\n" for i in range(10))
        + "        return payload\n"
        "\n"
        "    async def second_step(self, count: int) -> int:\n"
        + "".join(f"        acc_{i} = count + {i}\n" for i in range(10))
        + "        return acc_9\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    print(MAX_ITEMS)\n"
    )
    target = tmp_path / "pkg" / "service.py"
    target.parent.mkdir(parents=True)
    target.write_text(py_content, encoding="utf-8")

    service = ChunkService(max_chars=380, min_chars=40, overlap_chars=60)
    result = service.create_chunks(str(tmp_path), repository_id="org/repo")
    chunks = result["chunks"]

    _assert_exact_line_ranges(py_content, chunks, "pkg/service.py")
    assert all(c["repository_id"] == "org/repo" for c in chunks)
    assert all(c["language"] == "python" for c in chunks)
    assert all(c["file_name"] == "service.py" for c in chunks)
    assert all(c["file_extension"] == ".py" for c in chunks)
    assert all(c["file_category"] == "source_code" for c in chunks)

    by_symbol = {c["symbol_name"]: c for c in chunks if c["symbol_name"]}
    assert by_symbol["imports"]["chunk_type"] == "imports"
    assert by_symbol["health_check"]["chunk_type"] == "function"
    assert "@route('/health')" in by_symbol["health_check"]["content"]
    assert by_symbol["SmallBox"]["chunk_type"] == "class"
    assert "def value" in by_symbol["SmallBox"]["content"]

    method_chunks = [c for c in chunks if c["chunk_type"] == "method"]
    method_symbols = [c["symbol_name"] for c in method_chunks]
    assert "LargeProcessor.first_step" in method_symbols
    assert "LargeProcessor.second_step" in method_symbols


def test_python_syntax_error_falls_back_cleanly(tmp_path, caplog):
    broken_py = (
        "import os\n\n"
        "def broken_sig(:\n"
        "    return 1\n\n"
        "def valid_after_error():\n"
        "    return os.name\n"
    )
    (tmp_path / "broken.py").write_text(broken_py, encoding="utf-8")

    service = ChunkService(max_chars=500, min_chars=20, overlap_chars=50)
    with caplog.at_level(logging.WARNING):
        result = service.create_chunks(str(tmp_path))

    chunks = result["chunks"]
    _assert_exact_line_ranges(broken_py, chunks, "broken.py")
    assert "Python AST parse failed" in caplog.text
    combined = "\n".join(c["content"] for c in chunks)
    assert "def broken_sig" in combined
    assert "def valid_after_error" in combined


def test_typescript_and_javascript_chunking_handles_arrows_interfaces_and_classes(tmp_path):
    ts_content = (
        "import { useState } from 'react';\n"
        "import type { FC } from 'react';\n\n"
        "export interface UserProfile {\n"
        "  id: string;\n"
        "  name: string;\n"
        "}\n\n"
        "export type Role = 'admin' | 'member';\n\n"
        "export const createOrder = async (\n"
        "  userId: string,\n"
        "  options: { dryRun: boolean },\n"
        "): Promise<{ ok: boolean }> => {\n"
        "  // Comment with { fake brace }\n"
        "  const msg = `template ${userId} with } brace`;\n"
        "  return { ok: options.dryRun && Boolean(msg) };\n"
        "};\n\n"
        "export class OrderService {\n"
        "  async fetchAll(): Promise<string[]> {\n"
        + "".join(f"    const step{i} = '{i}';\n" for i in range(12))
        + "    return [];\n"
        "  }\n\n"
        "  async remove(id: string): Promise<void> {\n"
        + "".join(f"    const rm{i} = id + '{i}';\n" for i in range(12))
        + "  }\n"
        "}\n"
    )
    js_content = (
        "import path from 'node:path';\n\n"
        "export function helper(name) {\n"
        "  return path.join('/tmp', name);\n"
        "}\n"
    )
    (tmp_path / "orders.tsx").write_text(ts_content, encoding="utf-8")
    (tmp_path / "helper.js").write_text(js_content, encoding="utf-8")

    service = ChunkService(max_chars=450, min_chars=40, overlap_chars=60)
    result = service.create_chunks(str(tmp_path))

    ts_chunks = [c for c in result["chunks"] if c["file_path"] == "orders.tsx"]
    js_chunks = [c for c in result["chunks"] if c["file_path"] == "helper.js"]

    _assert_exact_line_ranges(ts_content, ts_chunks, "orders.tsx")
    _assert_exact_line_ranges(js_content, js_chunks, "helper.js")

    assert ts_chunks[0]["language"] == "typescript"
    assert js_chunks[0]["language"] == "javascript"

    ts_symbols = {c["symbol_name"]: c for c in ts_chunks if c["symbol_name"]}
    assert ts_symbols["imports"]["chunk_type"] == "imports"
    assert ts_symbols["UserProfile"]["chunk_type"] == "interface"
    assert ts_symbols["Role"]["chunk_type"] == "type"
    assert ts_symbols["createOrder"]["chunk_type"] == "function"
    assert "return { ok: options.dryRun" in ts_symbols["createOrder"]["content"]
    assert ts_symbols["OrderService.fetchAll"]["chunk_type"] == "method"
    assert ts_symbols["OrderService.remove"]["chunk_type"] == "method"


def test_go_and_rust_chunking_handles_lifetimes_raw_strings_and_impls(tmp_path):
    go_content = (
        "package server\n\n"
        'import (\n\t"context"\n\t"net/http"\n)\n\n'
        "type Handler struct {\n\tPort int\n}\n\n"
        "func NewHandler(port int) *Handler {\n\treturn &Handler{Port: port}\n}\n\n"
        "func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {\n"
        "\t_ = context.Background()\n"
        "\tw.WriteHeader(http.StatusOK)\n"
        "}\n"
    )
    rust_content = (
        "use std::fmt;\n\n"
        "pub struct Item<'a> {\n    pub label: &'a str,\n}\n\n"
        "impl<'a> Item<'a> {\n"
        "    pub fn describe(&self) -> &'a str {\n"
        '        let _fake = r#"fn not_a_func() { }"#;\n'
        + "".join(f"        let v{i} = {i};\n" for i in range(12))
        + "        self.label\n"
        "    }\n\n"
        "    pub fn short(&self) -> usize {\n"
        "        self.label.len()\n"
        "    }\n"
        "}\n"
    )
    (tmp_path / "server.go").write_text(go_content, encoding="utf-8")
    (tmp_path / "item.rs").write_text(rust_content, encoding="utf-8")

    service = ChunkService(max_chars=380, min_chars=30, overlap_chars=50)
    result = service.create_chunks(str(tmp_path))

    go_chunks = [c for c in result["chunks"] if c["file_path"] == "server.go"]
    rs_chunks = [c for c in result["chunks"] if c["file_path"] == "item.rs"]
    _assert_exact_line_ranges(go_content, go_chunks, "server.go")
    _assert_exact_line_ranges(rust_content, rs_chunks, "item.rs")

    go_symbols = {c["symbol_name"]: c["chunk_type"] for c in go_chunks}
    assert go_symbols["Handler"] == "struct"
    assert go_symbols["NewHandler"] == "function"
    assert go_symbols["Handler.ServeHTTP"] == "method"

    rs_pairs = {(c["symbol_name"], c["chunk_type"]) for c in rs_chunks}
    assert ("Item", "struct") in rs_pairs
    assert ("Item", "impl") in rs_pairs
    assert ("Item.describe", "method") in rs_pairs
    assert ("Item.short", "method") in rs_pairs
    assert "not_a_func" not in {c["symbol_name"] for c in rs_chunks}


def test_remaining_programming_languages_chunk_cleanly(tmp_path):
    files = {
        "Main.java": (
            "package com.example;\n\n"
            "public class Main {\n"
            "    public String greet(String name) {\n"
            + "".join(f'        String s{i} = "{i}";\n' for i in range(10))
            + '        return "hi " + name;\n'
            "    }\n"
            "}\n",
            "java",
            {"Main.greet"},
        ),
        "math.c": (
            "#include <stdio.h>\n"
            "#define SCALE 2\n\n"
            "int add(int a, int b) {\n    return (a + b) * SCALE;\n}\n",
            "c",
            {"add"},
        ),
        "engine.cpp": (
            "#include <string>\n\n"
            "namespace core {\n"
            "int runTask(int code) {\n"
            + "".join(f"    int val{i} = code + {i};\n" for i in range(10))
            + "    return val0;\n"
            "}\n"
            "}\n",
            "cpp",
            {"core.runTask"},
        ),
        "Controller.php": (
            "<?php\nnamespace App;\n\n"
            "class Controller {\n"
            "    public function index(): string {\n"
            + "".join(f"        $value_{i} = 'payload_{i}';\n" for i in range(12))
            + "        return 'ok';\n"
            "    }\n\n"
            "    public function store(): void {\n"
            "        echo 'stored';\n"
            "    }\n"
            "}\n",
            "php",
            {"Controller.index", "Controller.store"},
        ),
        "worker.rb": (
            "require 'json'\n\n"
            "class Worker\n"
            "  def perform(job_id)\n"
            + "".join(f"    step_{i} = 'job_' + job_id\n" for i in range(12))
            + "    step_0\n"
            "  end\n\n"
            "  def retry_count\n"
            "    3\n"
            "  end\n"
            "end\n",
            "ruby",
            {"Worker.perform", "Worker.retry_count"},
        ),
        "Program.cs": (
            "using System;\n\n"
            "public class Greeter {\n"
            "    public string Hello(string who) {\n"
            + "".join(f'        var a{i} = "{i}";\n' for i in range(10))
            + "        return who;\n"
            "    }\n"
            "}\n",
            "csharp",
            {"Greeter.Hello"},
        ),
        "App.kt": (
            "package com.app\n\n"
            "class App {\n"
            "    suspend fun load(id: String): String {\n"
            + "".join(f'        val v{i} = "{i}"\n' for i in range(10))
            + "        return id\n"
            "    }\n"
            "}\n",
            "kotlin",
            {"App.load"},
        ),
        "Service.swift": (
            "import Foundation\n\n"
            "struct Service {\n"
            "    func ping(host: String) -> Bool {\n"
            + "".join(f'        let p{i} = "{i}"\n' for i in range(10))
            + "        return !host.isEmpty\n"
            "    }\n"
            "}\n",
            "swift",
            {"Service.ping"},
        ),
    }

    for fname, (text, _, _) in files.items():
        (tmp_path / fname).write_text(text, encoding="utf-8")

    service = ChunkService(max_chars=260, min_chars=20, overlap_chars=40)
    result = service.create_chunks(str(tmp_path))

    for fname, (text, expected_lang, expected_symbols) in files.items():
        fchunks = [c for c in result["chunks"] if c["file_path"] == fname]
        _assert_exact_line_ranges(text, fchunks, fname)
        assert all(c["language"] == expected_lang for c in fchunks)
        found_symbols = {c["symbol_name"] for c in fchunks if c["symbol_name"]}
        assert expected_symbols.issubset(found_symbols), (
            f"Missing {expected_symbols} in {fname}: got {found_symbols}"
        )


def test_configuration_infrastructure_and_database_chunking(tmp_path):
    pkg_json = (
        "{\n"
        '  "name": "sample-web-app",\n'
        '  "version": "1.2.3",\n'
        '  "scripts": {\n'
        + ",\n".join(f'    "task{i}": "echo running task {i}"' for i in range(10))
        + "\n  },\n"
        '  "dependencies": {\n'
        + ",\n".join(f'    "pkg-{i}": "^{i}.0.0"' for i in range(10))
        + "\n  }\n"
        "}\n"
    )
    compose_yml = (
        "services:\n"
        "  web:\n"
        "    image: node:20\n"
        + "".join(f"    # web setting {i}\n" for i in range(8))
        + "    ports:\n      - '3000:3000'\n"
        "  db:\n"
        "    image: postgres:16\n"
        + "".join(f"    # db setting {i}\n" for i in range(8))
        + "    ports:\n      - '5432:5432'\n"
    )
    toml_cfg = (
        "[project]\n"
        'name = "demo"\n\n'
        "[tool.ruff]\n"
        "line-length = 100\n"
    )
    dockerfile = (
        "FROM python:3.12-slim AS builder\n"
        "WORKDIR /app\n"
        "RUN apt-get update && \\\n"
        "    apt-get install -y curl\n\n"
        "FROM python:3.12-slim AS runtime\n"
        "WORKDIR /app\n"
        'CMD ["uvicorn", "app.main:app"]\n'
    )
    deploy_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "build_app() {\n"
        "  echo 'building'\n"
        "}\n\n"
        "deploy_app()\n"
        "{\n"
        "  echo 'deploying'\n"
        "}\n"
    )
    schema_sql = (
        "CREATE TABLE users (\n"
        "  id SERIAL PRIMARY KEY,\n"
        "  email VARCHAR(255) NOT NULL\n"
        ");\n\n"
        "CREATE OR REPLACE FUNCTION touch_updated_at()\n"
        "RETURNS TRIGGER AS $$\n"
        "BEGIN\n"
        "  NEW.updated_at = NOW();\n"
        "  RETURN NEW;\n"
        "END;\n"
        "$$ LANGUAGE plpgsql;\n"
    )
    env_example = "DATABASE_URL=postgresql://localhost:5432/app\n\nREDIS_URL=redis://localhost:6379\n"

    samples = {
        "package.json": pkg_json,
        "docker-compose.yml": compose_yml,
        "pyproject.toml": toml_cfg,
        "Dockerfile": dockerfile,
        "deploy.sh": deploy_sh,
        "schema.sql": schema_sql,
        ".env.example": env_example,
    }
    for fname, content in samples.items():
        (tmp_path / fname).write_text(content, encoding="utf-8")

    service = ChunkService(max_chars=260, min_chars=30, overlap_chars=40)
    result = service.create_chunks(str(tmp_path))

    for fname, content in samples.items():
        fchunks = [c for c in result["chunks"] if c["file_path"] == fname]
        _assert_exact_line_ranges(content, fchunks, fname)

    pkg_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "package.json"}
    assert "scripts" in pkg_syms
    assert "dependencies" in pkg_syms

    yml_chunks = [c for c in result["chunks"] if c["file_path"] == "docker-compose.yml"]
    assert all(c["chunk_type"] == "infrastructure" for c in yml_chunks)
    assert any(c["symbol_name"] == "services.web" for c in yml_chunks)
    assert any(c["symbol_name"] == "services.db" for c in yml_chunks)

    toml_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "pyproject.toml"}
    assert {"project", "tool.ruff"}.issubset(toml_syms)

    dock_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "Dockerfile"}
    assert {"builder", "runtime"}.issubset(dock_syms)

    sh_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "deploy.sh"}
    assert {"build_app", "deploy_app"}.issubset(sh_syms)

    sql_chunks = [c for c in result["chunks"] if c["file_path"] == "schema.sql"]
    assert len(sql_chunks) == 2
    assert [c["symbol_name"] for c in sql_chunks] == ["users", "touch_updated_at"]
    assert "RETURN NEW;" in sql_chunks[1]["content"]


def test_markdown_and_frontend_assets_chunking(tmp_path):
    md_content = (
        "# Project Overview\n"
        "Main documentation text.\n\n"
        "## Quick Start\n"
        "```python\n"
        "# Comment inside code fence should not split section\n"
        "print('hello')\n"
        "```\n\n"
        "## Architecture\n"
        "Uses FastAPI and ChromaDB.\n"
    )
    html_content = (
        "<!doctype html>\n"
        "<html>\n"
        "<head>\n"
        "  <title>App</title>\n"
        + "".join(f'  <meta name="k{i}" content="long metadata value {i}">\n' for i in range(6))
        + "</head>\n"
        "<body>\n"
        "<main>\n"
        "  <h1>Welcome</h1>\n"
        + "".join(f"  <p>Paragraph content number {i}</p>\n" for i in range(6))
        + "</main>\n"
        "</body>\n"
        "</html>\n"
    )
    scss_content = (
        "@import 'reset';\n"
        "$primary: #3b82f6;\n\n"
        ".header {\n"
        "  color: $primary;\n"
        "  display: flex;\n"
        "}\n\n"
        ".footer {\n"
        "  padding: 16px;\n"
        "  background: #111;\n"
        "}\n"
    )

    (tmp_path / "README.md").write_text(md_content, encoding="utf-8")
    (tmp_path / "index.html").write_text(html_content, encoding="utf-8")
    (tmp_path / "styles.scss").write_text(scss_content, encoding="utf-8")

    service = ChunkService(max_chars=260, min_chars=20, overlap_chars=40)
    result = service.create_chunks(str(tmp_path))

    md_chunks = [c for c in result["chunks"] if c["file_path"] == "README.md"]
    _assert_exact_line_ranges(md_content, md_chunks, "README.md")
    assert [c["symbol_name"] for c in md_chunks] == [
        "Project Overview",
        "Quick Start",
        "Architecture",
    ]
    assert "# Comment inside code fence" in md_chunks[1]["content"]

    html_chunks = [c for c in result["chunks"] if c["file_path"] == "index.html"]
    _assert_exact_line_ranges(html_content, html_chunks, "index.html")
    assert any(c["symbol_name"] == "head" for c in html_chunks)
    assert any(c["symbol_name"] == "main" for c in html_chunks)

    scss_chunks = [c for c in result["chunks"] if c["file_path"] == "styles.scss"]
    _assert_exact_line_ranges(scss_content, scss_chunks, "styles.scss")
    scss_syms = [c["symbol_name"] for c in scss_chunks if c["symbol_name"]]
    assert ".header" in scss_syms
    assert ".footer" in scss_syms


def test_oversized_function_overlap_not_applied_across_distinct_functions(tmp_path):
    long_lines = "".join(
        f"    step_{i:02d} = 'line_payload_{i:02d}_abcdefghijklmnop'\n"
        for i in range(15)
    )
    py_content = (
        "def huge_func():\n"
        + long_lines
        + "    return step_14\n\n"
        "def small_after():\n"
        "    return 'done'\n"
    )
    (tmp_path / "big.py").write_text(py_content, encoding="utf-8")

    service = ChunkService(max_chars=260, min_chars=30, overlap_chars=90)
    result = service.create_chunks(str(tmp_path))
    chunks = result["chunks"]

    _assert_exact_line_ranges(py_content, chunks, "big.py")
    huge_chunks = [c for c in chunks if c["symbol_name"] == "huge_func"]
    small_chunks = [c for c in chunks if c["symbol_name"] == "small_after"]

    assert len(huge_chunks) >= 2
    assert len(small_chunks) == 1
    # Overlap occurs between consecutive chunks of the oversized block:
    for prev, nxt in zip(huge_chunks, huge_chunks[1:]):
        assert nxt["start_line"] > prev["start_line"]
        assert nxt["start_line"] <= prev["end_line"]
    # Zero overlap across separate functions:
    assert huge_chunks[-1]["end_line"] < small_chunks[0]["start_line"]


def test_unusually_long_single_line_splits_cleanly_with_deterministic_order(tmp_path):
    giant_line = "x = '" + ("A" * 180) + "'\n"
    trailing = "def tail_fn():\n    return 1\n"
    content = giant_line + trailing
    (tmp_path / "long_line.py").write_text(content, encoding="utf-8")

    service = ChunkService(max_chars=60, min_chars=10, overlap_chars=15)
    first = service.create_chunks(str(tmp_path), repository_id="repo-1")
    second = service.create_chunks(str(tmp_path), repository_id="repo-1")

    chunks = first["chunks"]
    long_line_chunks = [c for c in chunks if c["start_line"] == 1 and c["end_line"] == 1]
    assert len(long_line_chunks) >= 3
    assert all(len(c["content"]) <= 60 for c in chunks)
    assert chunks[-1]["symbol_name"] == "tail_fn"
    assert chunks[-1]["start_line"] == 2
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))

    comparable_first = [{k: v for k, v in c.items() if k != "id"} for c in chunks]
    comparable_second = [{k: v for k, v in c.items() if k != "id"} for c in second["chunks"]]
    assert comparable_first == comparable_second


def test_empty_file_produces_no_chunks(tmp_path):
    (tmp_path / "empty.py").write_text("   \n\n\t\n", encoding="utf-8")
    service = ChunkService()
    result = service.create_chunks(str(tmp_path))

    assert result["files_processed"] == 0
    assert result["files_skipped"] == 1
    assert result["chunks_created"] == 0
    assert result["chunks"] == []


def test_chunk_service_accepts_repository_id_and_posix_paths(tmp_path):
    nested = tmp_path / "src" / "auth" / "tokens.py"
    nested.parent.mkdir(parents=True)
    nested.write_text("def issue():\n    return 'tok'\n", encoding="utf-8")

    service = ChunkService()
    result = service.create_chunks(str(tmp_path), repository_id="owner/repo")

    assert result["repository_id"] == "owner/repo"
    chunk = result["chunks"][0]
    assert chunk["file_path"] == "src/auth/tokens.py"
    assert Path(chunk["file_path"]).as_posix() == "src/auth/tokens.py"
    assert chunk["file_name"] == "tokens.py"


def test_malformed_braces_xml_ini_and_css_media_fallback(tmp_path):
    broken_ts = (
        "export function unclosed(x: number) {\n"
        + "".join(f"  const line{i} = x + {i};\n" for i in range(10))
    )
    pom_xml = (
        "<project>\n"
        "  <properties>\n    <java.version>21</java.version>\n  </properties>\n"
        "  <dependencies>\n"
        + "".join(
            f"    <dependency><artifactId>lib-{i}</artifactId></dependency>\n"
            for i in range(6)
        )
        + "  </dependencies>\n"
        "</project>\n"
    )
    alembic_ini = "[alembic]\nscript_location = migrations\n\n[loggers]\nkeys = root\n"
    media_css = (
        "@media (max-width: 768px) {\n"
        "  .panel {\n    padding: 8px;\n    margin: 4px;\n  }\n"
        "  .sidebar {\n"
        + "".join(f"    --gap-{i}: {i}px;\n" for i in range(10))
        + "    display: none;\n"
        "  }\n"
        "}\n"
    )

    samples = {
        "broken.ts": broken_ts,
        "pom.xml": pom_xml,
        "alembic.ini": alembic_ini,
        "responsive.css": media_css,
    }
    for fname, content in samples.items():
        (tmp_path / fname).write_text(content, encoding="utf-8")

    service = ChunkService(max_chars=180, min_chars=20, overlap_chars=40)
    result = service.create_chunks(str(tmp_path))

    for fname, content in samples.items():
        fchunks = [c for c in result["chunks"] if c["file_path"] == fname]
        _assert_exact_line_ranges(content, fchunks, fname)

    xml_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "pom.xml"}
    assert {"properties", "dependencies"}.issubset(xml_syms)

    ini_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "alembic.ini"}
    assert {"alembic", "loggers"}.issubset(ini_syms)

    css_syms = {c["symbol_name"] for c in result["chunks"] if c["file_path"] == "responsive.css"}
    assert ".panel" in css_syms
    assert ".sidebar" in css_syms


def test_python_class_header_coalesces_with_first_method_and_keeps_methods_separate(tmp_path):
    py_content = (
        "import logging\n\n"
        "logger = logging.getLogger(__name__)\n\n"
        "class PredictionService:\n"
        "    def __init__(self):\n"
        "        self.market = 'NSE'\n\n"
        "    @staticmethod\n"
        "    def predict_next_day(values: list[float]) -> float:\n"
        + "".join(f"        step_{i} = values[0] + {i}\n" for i in range(18))
        + "        return step_17\n\n"
        "    def evaluate(self) -> dict:\n"
        + "".join(f"        metric_{i} = {i} * 0.1\n" for i in range(18))
        + "        return {'score': metric_17}\n"
    )
    (tmp_path / "prediction.py").write_text(py_content, encoding="utf-8")

    service = ChunkService(max_chars=1200, min_chars=100, overlap_chars=250)
    result = service.create_chunks(str(tmp_path), repository_id="org/repo")
    chunks = result["chunks"]

    _assert_exact_line_ranges(py_content, chunks, "prediction.py")
    assert all(len(c["content"]) <= 1200 for c in chunks)
    # Class header must not be an isolated 24-char chunk
    assert not any(c["content"].strip() == "class PredictionService:" for c in chunks)
    # First chunk or method chunk pairs class header with __init__
    init_chunks = [c for c in chunks if "def __init__" in c["content"]]
    assert len(init_chunks) == 1
    assert "class PredictionService:" in init_chunks[0]["content"]
    # Methods remain distinct and decorator stays attached to predict_next_day
    pred_chunks = [c for c in chunks if c["symbol_name"] == "PredictionService.predict_next_day"]
    eval_chunks = [c for c in chunks if c["symbol_name"] == "PredictionService.evaluate"]
    assert pred_chunks and eval_chunks
    assert "@staticmethod" in pred_chunks[0]["content"]


def test_python_short_unrelated_functions_are_not_merged(tmp_path):
    py_content = (
        "def alpha(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def beta(y: int) -> int:\n"
        "    return y * 2\n"
    )
    (tmp_path / "funcs.py").write_text(py_content, encoding="utf-8")

    service = ChunkService(max_chars=1200, min_chars=100, overlap_chars=250)
    result = service.create_chunks(str(tmp_path), repository_id="org/repo")
    chunks = result["chunks"]

    _assert_exact_line_ranges(py_content, chunks, "funcs.py")
    assert [c["symbol_name"] for c in chunks] == ["alpha", "beta"]


def test_js_ts_use_client_coalesced_and_components_kept_separate(tmp_path):
    tsx_content = (
        '"use client";\n\n'
        'import { useState } from "react";\n'
        'import { Card } from "@/components/ui/card";\n\n'
        "export function FirstCard({ title }: { title: string }) {\n"
        "  const [open, setOpen] = useState(false);\n"
        "  return <Card>{title}</Card>;\n"
        "}\n\n"
        "export function SecondPanel({ value }: { value: number }) {\n"
        "  return <div>{value}</div>;\n"
        "}\n"
    )
    cfg_content = (
        'import type { NextConfig } from "next";\n\n'
        "const nextConfig: NextConfig = {\n"
        "  reactStrictMode: true,\n"
        "};\n\n"
        "export default nextConfig;\n"
    )
    (tmp_path / "panel.tsx").write_text(tsx_content, encoding="utf-8")
    (tmp_path / "next.config.ts").write_text(cfg_content, encoding="utf-8")

    service = ChunkService(max_chars=1200, min_chars=100, overlap_chars=250)
    result = service.create_chunks(str(tmp_path), repository_id="org/repo")
    panel_chunks = [c for c in result["chunks"] if c["file_path"] == "panel.tsx"]
    cfg_chunks = [c for c in result["chunks"] if c["file_path"] == "next.config.ts"]

    _assert_exact_line_ranges(tsx_content, panel_chunks, "panel.tsx")
    _assert_exact_line_ranges(cfg_content, cfg_chunks, "next.config.ts")

    # "use client"; is merged into imports, not emitted standalone
    assert not any(c["content"].strip() == '"use client";' for c in panel_chunks)
    assert '"use client";' in panel_chunks[0]["content"]
    assert panel_chunks[0]["chunk_type"] == "imports"

    # Unrelated React components remain separate
    symbols = [c["symbol_name"] for c in panel_chunks]
    assert "FirstCard" in symbols
    assert "SecondPanel" in symbols

    # Small config file imports + config + export default coalesce cleanly
    assert len(cfg_chunks) == 1
    assert "export default nextConfig;" in cfg_chunks[0]["content"]


def test_tiny_and_empty_files_handled_safely_with_metadata(tmp_path):
    (tmp_path / "empty.py").write_text("   \n\n", encoding="utf-8")
    (tmp_path / "tiny.py").write_text("VERSION = '1.0'\n", encoding="utf-8")

    service = ChunkService(max_chars=1200, min_chars=100, overlap_chars=250)
    result = service.create_chunks(str(tmp_path), repository_id="org/repo")
    chunks = result["chunks"]

    assert len(chunks) == 1
    c = chunks[0]
    assert c["file_path"] == "tiny.py"
    assert c["repository_id"] == "org/repo"
    assert c["language"] == "python"
    assert c["start_line"] == 1
    assert c["end_line"] == 1
    assert c["content"] == "VERSION = '1.0'"
