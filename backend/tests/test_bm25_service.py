import pytest

from app.services.search.bm25_service import BM25IndexService, tokenize_code


def test_tokenize_code_handles_identifiers_paths_and_stopwords():
    tokens = tokenize_code(
        "Where in the code is calculate_tax_rate or getUserProfile inside src/auth/tokens.py?"
    )
    assert "calculate_tax_rate" in tokens
    assert "calculate" in tokens
    assert "tax" in tokens
    assert "rate" in tokens
    assert "getuserprofile" in tokens
    assert "get" in tokens
    assert "user" in tokens
    assert "profile" in tokens
    assert "src/auth/tokens.py" in tokens
    assert "tokens.py" in tokens or ("tokens" in tokens and "py" in tokens)

    # Common English stop words & single alpha chars removed
    for stop in ("where", "in", "the", "is", "or"):
        assert stop not in tokens

    # Pure punctuation and stop-word-only text produce no tokens
    assert tokenize_code("() [] {} === -> ::") == []
    assert tokenize_code("how is the and or") == []

    # Acronym + PascalCase + dotted config files
    dotted = tokenize_code("Check HTTPServer config in .env.example and docker-compose.yml (v2)")
    assert "httpserver" in dotted
    assert "http" in dotted
    assert "server" in dotted
    assert ".env.example" in dotted
    assert "docker-compose.yml" in dotted
    assert "v2" in dotted


def _make_chunk(
    chunk_id: str,
    file_path: str,
    content: str,
    *,
    repository_id: str = "acme/demo",
    repository: str = "demo",
    symbol_name: str = "",
    start_line: int = 1,
    end_line: int = 5,
    chunk_index: int = 0,
    language: str = "python",
):
    return {
        "id": chunk_id,
        "repository": repository,
        "repository_id": repository_id,
        "file_path": file_path,
        "file_name": file_path.rsplit("/", 1)[-1],
        "file_extension": f".{file_path.rsplit('.', 1)[-1]}" if "." in file_path else "",
        "file_category": "source_code",
        "language": language,
        "start_line": start_line,
        "end_line": end_line,
        "chunk_index": chunk_index,
        "chunk_type": "function" if symbol_name else "block",
        "symbol_name": symbol_name,
        "file_hash": "fh",
        "content_hash": f"ch_{chunk_id}",
        "content": content,
    }


def test_bm25_exact_symbol_filepath_error_and_lucene_small_corpus(tmp_path):
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")

    chunks = [
        _make_chunk(
            "c_tax",
            "src/billing/taxes.py",
            (
                "MAX_TAX_RETRIES = 3\n"
                "def calculate_tax_rate(subtotal: float) -> float:\n"
                "    return subtotal * 0.08\n"
            ),
            symbol_name="calculate_tax_rate",
        ),
        _make_chunk(
            "c_auth",
            "src/auth/tokens.py",
            "def validate_jwt(token: str) -> bool:\n    return bool(token)\n",
            symbol_name="validate_jwt",
        ),
        _make_chunk(
            "c_err",
            "src/net/client.ts",
            "if (err.code === 'ECONNREFUSED') { throw new ConnectionRefusedError('upstream'); }",
            symbol_name="connectUpstream",
            language="typescript",
        ),
        _make_chunk(
            "c_env",
            ".env.example",
            "DATABASE_URL=postgresql://localhost:5432/app\n",
            language="env",
        ),
    ]

    index_path = bm25.build_index("acme/demo", "demo", chunks)
    assert index_path.is_file()
    assert bm25.has_index("acme/demo")
    assert bm25.count_documents("acme/demo") == 4

    # Exact function name
    res_fn = bm25.search("acme/demo", "calculate_tax_rate", top_k=3)
    assert res_fn
    assert res_fn[0].chunk_id == "c_tax"
    assert res_fn[0].score > 0.0

    # Constant / uppercase symbol
    res_const = bm25.search("acme/demo", "MAX_TAX_RETRIES", top_k=3)
    assert res_const[0].chunk_id == "c_tax"

    # Error code & PascalCase error class
    res_err = bm25.search("acme/demo", "ECONNREFUSED ConnectionRefusedError", top_k=3)
    assert res_err[0].chunk_id == "c_err"

    # File path match even when content doesn't repeat the path
    res_path = bm25.search("acme/demo", "src/auth/tokens.py", top_k=3)
    assert res_path[0].chunk_id == "c_auth"

    # Config dotfile match
    res_env = bm25.search("acme/demo", ".env.example", top_k=3)
    assert res_env[0].chunk_id == "c_env"

    # Non-matching / punctuation queries
    assert bm25.search("acme/demo", "nonexistent_symbol_xyz") == []
    assert bm25.search("acme/demo", "?! () []") == []
    assert bm25.search("acme/missing-repo", "calculate_tax_rate") == []


def test_bm25_reindex_replaces_stale_chunks_isolates_repos_and_deletes(tmp_path):
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")

    alice_chunks_v1 = [
        _make_chunk(
            "a1",
            "app/alice.py",
            "def alice_legacy_handler():\n    return 'legacy'\n",
            repository_id="alice/app",
            repository="app",
            symbol_name="alice_legacy_handler",
        ),
        _make_chunk(
            "a2",
            "app/shared.py",
            "SHARED_TOKEN = 'alpha'\n",
            repository_id="alice/app",
            repository="app",
        ),
    ]
    bob_chunks = [
        _make_chunk(
            "b1",
            "app/bob.py",
            "def bob_only_handler():\n    return 'bob'\n",
            repository_id="bob/app",
            repository="app",
            symbol_name="bob_only_handler",
        ),
        _make_chunk(
            "b2",
            "app/shared.py",
            "SHARED_TOKEN = 'beta'\n",
            repository_id="bob/app",
            repository="app",
        ),
    ]

    bm25.build_index("alice/app", "app", alice_chunks_v1)
    bm25.build_index("bob/app", "app", bob_chunks)

    # Repository isolation on same short repo name ("app")
    alice_res = bm25.search("alice/app", "SHARED_TOKEN")
    assert [h.chunk_id for h in alice_res] == ["a2"]
    assert bm25.search("alice/app", "bob") == []
    assert bm25.search("bob/app", "alice") == []

    # Re-index alice with legacy chunk removed
    alice_chunks_v2 = [
        _make_chunk(
            "a3",
            "app/alice_new.py",
            "def alice_v2_handler():\n    return 'v2'\n",
            repository_id="alice/app",
            repository="app",
            symbol_name="alice_v2_handler",
        ),
    ]
    bm25.build_index("alice/app", "app", alice_chunks_v2)

    assert bm25.count_documents("alice/app") == 1
    assert bm25.search("alice/app", "legacy") == []
    assert [h.chunk_id for h in bm25.search("alice/app", "alice_v2_handler")] == ["a3"]

    # Bob stays untouched
    assert bm25.count_documents("bob/app") == 2
    assert [h.chunk_id for h in bm25.search("bob/app", "bob_only_handler")] == ["b1"]

    # Delete alice index cleanly (verifies SQLite file handles are released on Windows)
    assert bm25.delete_index("alice/app") is True
    assert bm25.has_index("alice/app") is False
    assert bm25.delete_index("alice/app") is False
    assert bm25.has_index("bob/app") is True


def test_bm25_empty_chunks_and_parameter_validation(tmp_path):
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index("acme/empty", "empty", [])
    assert bm25.has_index("acme/empty") is True
    assert bm25.count_documents("acme/empty") == 0
    assert bm25.search("acme/empty", "anything") == []

    with pytest.raises(ValueError, match="k1"):
        BM25IndexService(storage_dir=tmp_path / "bm25", k1=0.0)
    with pytest.raises(ValueError, match="b"):
        BM25IndexService(storage_dir=tmp_path / "bm25", b=1.5)
    with pytest.raises(ValueError, match="default_top_k"):
        BM25IndexService(storage_dir=tmp_path / "bm25", default_top_k=0)
