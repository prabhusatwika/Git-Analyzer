import logging
from unittest.mock import MagicMock, patch

from app.schemas.chat import ChatResponse
from app.schemas.repo_profile import (
    DetectedTechnology,
    DirectoryNode,
    EntryPointInfo,
    EvidenceItem,
    FileStatistics,
    ReadmeSummary,
    RepositoryProfile,
)
from app.services.rag.citation_verifier import (
    CitationEvidenceAlignment,
    CitationStatus,
    CitationValiditySummaryStatus,
    ClaimEvidenceStatus,
    _looks_like_file_path,
    align_citations_with_evidence,
    apply_citation_verification,
    build_allowed_citations,
    clean_empty_and_duplicate_markdown_headings,
    resolve_aligned_sources,
    verify_citations,
)
from app.services.rag.context_packer import (
    PackedContextResult,
    PackedContextUnit,
    pack_context,
)
from app.services.rag.prompt_service import format_repository_profile_summary
from app.services.rag.rag_service import RAGService


def _make_packed(units: list[PackedContextUnit]) -> PackedContextResult:
    return PackedContextResult(
        units=tuple(units),
        formatted_context="",
        context_used=len(units),
        sources=[
            {"file_path": u.file_path, "language": u.language}
            for u in units
            if u.file_path
        ],
        budget_chars=5000,
        used_chars=500,
        raw_chunk_count=len(units),
        dropped_empty_count=0,
        deduplicated_count=0,
        merged_count=0,
        dropped_budget_count=0,
        truncated_unit_count=0,
    )


def _unit(
    file_path: str,
    start_line: int | None,
    end_line: int | None,
    *,
    repository_id: str = "acme/repo",
    language: str = "python",
    content: str = "def ok(): pass",
    symbol_name: str = "ok",
) -> PackedContextUnit:
    return PackedContextUnit(
        file_path=file_path,
        language=language,
        repository_id=repository_id,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        chunk_type="function",
        content=content,
        rank=0,
        chunk_index=0,
        source_chunk_ids=("c1",),
    )


def test_citation_extraction_exact_valid_formats_and_punctuation():
    packed = _make_packed(
        [
            _unit("README.md", None, None, language="markdown"),
            _unit("src/app.py", 10, 10),
            _unit("backend/services/auth.py", 10, 25),
            _unit("app/api/auth/[...nextauth]/route.ts", 1, 15, language="typescript"),
        ]
    )

    answer = (
        "Overview ([README.md]). "
        "Single line **[src/app.py:L10]**: "
        "Range [backend/services/auth.py:L10-L25], and repeated [src/app.py:L10]; "
        'also handler "[app/api/auth/[...nextauth]/route.ts:L1-L15]".'
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")

    assert res.status == CitationValiditySummaryStatus.VALID
    assert res.total_citation_count == 5
    assert res.valid_citation_count == 5
    assert res.invalid_citation_count == 0
    assert res.valid_citations == (
        "[README.md]",
        "[src/app.py:L10]",
        "[backend/services/auth.py:L10-L25]",
        "[src/app.py:L10]",
        "[app/api/auth/[...nextauth]/route.ts:L1-L15]",
    )
    assert res.invalid_citations == ()
    assert res.invalid_reasons == {}
    assert apply_citation_verification(answer, res) == answer


def test_windows_and_posix_repository_relative_paths_normalize_without_prefix_aliases():
    def _pack(file_path: str, chunk_id: str) -> PackedContextResult:
        return pack_context(
            search_results={
                "ids": [[chunk_id]],
                "documents": [["def main(): return True"]],
                "metadatas": [[
                    {
                        "repository_id": "acme/repo",
                        "file_path": file_path,
                        "language": "python",
                        "start_line": 1,
                        "end_line": 1,
                        "symbol_name": "main",
                    }
                ]],
            },
            default_repository="acme/repo",
            max_context_chars=2000,
        )

    windows_packed = _pack(r"backend\app\main.py", "windows")
    posix_packed = _pack("./backend/app/main.py", "posix")
    assert windows_packed.units[0].file_path == "backend/app/main.py"
    assert posix_packed.units[0].file_path == "backend/app/main.py"

    for packed in (windows_packed, posix_packed):
        result = verify_citations(
            "Entrypoint `main` [backend/app/main.py:L1].",
            packed,
            repository_id="acme/repo",
        )
        assert result.valid_citations == ("[backend/app/main.py:L1]",)
        duplicated_prefix = verify_citations(
            "Entrypoint `main` [backend/backend/app/main.py:L1].",
            packed,
            repository_id="acme/repo",
        )
        assert duplicated_prefix.citations[0].status == CitationStatus.INVALID_FILE


def test_negative_citation_line_number_is_rejected():
    packed = _make_packed([_unit("src/app.py", 1, 10)])
    result = verify_citations("Invalid [src/app.py:L-1].", packed, repository_id="acme/repo")
    assert result.citations[0].status == CitationStatus.MALFORMED
    assert result.valid_citations == ()


def test_citation_validation_rejects_invalid_files_ranges_overlaps_and_malformed():
    packed = _make_packed(
        [
            _unit("src/app.py", 10, 25),
            _unit("src/single.py", 42, 42),
        ]
    )

    answer = (
        "Valid [src/app.py:L10-L25]. "
        "Bad file [src/missing.py:L1-L5]. "
        "Bad single line [src/app.py:L99]. "
        "Wider fabricated [src/app.py:L1-L50]. "
        "Overlap subset [src/app.py:L12-L20]. "
        "File-level when ranged [src/app.py]. "
        "Wrong single [src/single.py:L42-L43]. "
        "Reversed [src/app.py:L25-L10]. "
        "Zero [src/app.py:L0]. "
        "Missing L [src/app.py:10-20]. "
        "Half L [src/app.py:L10-20]. "
        "Equal range [src/app.py:L10-L10]. "
        "Bad text [src/app.py:Labc]. "
        "Padded [ src/app.py ]."
    )

    res = verify_citations(answer, packed)
    assert res.status == CitationValiditySummaryStatus.PARTIAL_INVALID
    assert res.valid_citation_count == 1
    assert res.valid_citations == ("[src/app.py:L10-L25]",)
    assert res.total_citation_count == 14
    assert res.invalid_citation_count == 13

    by_handle = {c.raw_handle: c.status for c in res.citations}
    assert by_handle["[src/app.py:L10-L25]"] == CitationStatus.VALID
    assert by_handle["[src/missing.py:L1-L5]"] == CitationStatus.INVALID_FILE
    assert by_handle["[src/app.py:L99]"] == CitationStatus.INVALID_LINE_RANGE
    assert by_handle["[src/app.py:L1-L50]"] == CitationStatus.INVALID_LINE_RANGE
    assert by_handle["[src/app.py:L12-L20]"] == CitationStatus.INVALID_LINE_RANGE
    assert by_handle["[src/app.py]"] == CitationStatus.INVALID_LINE_RANGE
    assert by_handle["[src/single.py:L42-L43]"] == CitationStatus.INVALID_LINE_RANGE
    assert by_handle["[src/app.py:L25-L10]"] == CitationStatus.MALFORMED
    assert by_handle["[src/app.py:L0]"] == CitationStatus.MALFORMED
    assert by_handle["[src/app.py:10-20]"] == CitationStatus.MALFORMED
    assert by_handle["[src/app.py:L10-20]"] == CitationStatus.MALFORMED
    assert by_handle["[src/app.py:L10-L10]"] == CitationStatus.MALFORMED
    assert by_handle["[src/app.py:Labc]"] == CitationStatus.MALFORMED
    assert by_handle["[ src/app.py ]"] == CitationStatus.MALFORMED


def test_markdown_links_ordinary_brackets_and_code_examples_are_not_false_matches():
    packed = _make_packed([_unit("src/app.py", 1, 5)])
    answer = (
        "The endpoint validates requests [src/app.py:L1-L5].\n"
        "Status [VERIFIED] [TODO] [1] [x] [yes/no] [CI/CD] [v1.2.3] [see above].\n"
        "Note [NOTE: Partial file context for src/other.py: omitted].\n"
        "See docs: [src/missing.py](https://example.com), "
        "image ![alt.png](img.png), ref [src/missing.py][ref1].\n"
        "[ref1]: https://example.com\n"
        "Dynamic route path app/api/[...nextauth]/route.ts is used.\n"
        "Inline code example `items[src/fake.py:L1-L9]` and `data[config.json]`.\n"
        "```python\n"
        "cfg = registry[src/fake.py]\n"
        "refs = ['[src/fake.py:L1-L3]']\n"
        "```\n"
    )

    res = verify_citations(answer, packed)
    assert res.status == CitationValiditySummaryStatus.VALID
    assert res.total_citation_count == 1
    assert res.valid_citations == ("[src/app.py:L1-L5]",)
    assert res.invalid_citations == ()
    assert apply_citation_verification(answer, res) == answer


def test_context_boundary_excludes_unpacked_omitted_or_unverified_units():
    # Search retrieved 2 files, but tight budget packs only file 1 and drops file 2.
    search_results = {
        "ids": [["c1", "c2"]],
        "documents": [
            ["def packed_fn():\n    return 1", "def dropped_fn():\n    return 'x' * 400"]
        ],
        "metadatas": [
            [
                {
                    "repository_id": "acme/repo",
                    "file_path": "src/packed.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "packed_fn",
                    "chunk_type": "function",
                },
                {
                    "repository_id": "acme/repo",
                    "file_path": "src/dropped.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 30,
                    "symbol_name": "dropped_fn",
                    "chunk_type": "function",
                },
            ]
        ],
        "distances": [[0.1, 0.2]],
    }
    packed = pack_context(
        search_results=search_results,
        default_repository="acme/repo",
        max_context_chars=260,
    )
    assert packed.context_used == 1

    # Packed file works; retrieved-but-omitted file & indexed-only file must be INVALID_FILE.
    ans = (
        "Kept [src/packed.py:L1-L2], "
        "dropped [src/dropped.py:L10-L30], "
        "indexed_only [src/indexed_only.py]."
    )
    res = verify_citations(ans, packed, repository_id="acme/repo")
    statuses = {c.raw_handle: c.status for c in res.citations}
    assert statuses["[src/packed.py:L1-L2]"] == CitationStatus.VALID
    assert statuses["[src/dropped.py:L10-L30]"] == CitationStatus.INVALID_FILE
    assert statuses["[src/indexed_only.py]"] == CitationStatus.INVALID_FILE

    # Missing/unverified or invalid reversed metadata cannot validate line-specific citations.
    unverified_packed = _make_packed(
        [
            _unit("src/no_lines.py", None, None),
            _unit("src/bad_lines.py", 50, 10),
            _unit("other/repo_file.py", 1, 5, repository_id="other/repo"),
        ]
    )
    allowed = build_allowed_citations(unverified_packed, repository_id="acme/repo")
    assert allowed.handles == frozenset({"[src/no_lines.py]", "[src/bad_lines.py]"})
    assert [e.handle for e in allowed.entries] == [
        "[src/no_lines.py]",
        "[src/bad_lines.py]",
    ]

    check_unverified = verify_citations(
        "Ok [src/no_lines.py] and [src/bad_lines.py]; "
        "bad [src/no_lines.py:L10] and [src/bad_lines.py:L50-L10] and [other/repo_file.py:L1-L5].",
        unverified_packed,
        repository_id="acme/repo",
    )
    assert check_unverified.valid_citations == ("[src/no_lines.py]", "[src/bad_lines.py]")
    u_statuses = {c.raw_handle: c.status for c in check_unverified.citations}
    assert u_statuses["[src/no_lines.py:L10]"] == CitationStatus.INVALID_LINE_RANGE
    assert u_statuses["[src/bad_lines.py:L50-L10]"] == CitationStatus.MALFORMED
    assert u_statuses["[other/repo_file.py:L1-L5]"] == CitationStatus.INVALID_FILE


def test_apply_citation_verification_handles_no_citations_mixed_and_all_invalid():
    packed = _make_packed(
        [_unit("src/app.py", 1, 10, content="def startup(): return True", symbol_name="startup")]
    )

    # 1. No citations -> preserved unchanged with NO_CITATIONS status
    plain = "The service configures HTTP routing cleanly."
    res_plain = verify_citations(plain, packed)
    assert res_plain.status == CitationValiditySummaryStatus.NO_CITATIONS
    assert res_plain.total_citation_count == 0
    assert apply_citation_verification(plain, res_plain) == plain

    # 2. Mixed valid + invalid -> removes only invalid handles, keeps valid & all paragraphs
    mixed = (
        "Paragraph one explains `startup` [src/app.py:L1-L10] and helper [src/ghost.py:L5].\n\n"
        "Paragraph two:\n"
        "- `startup` is a valid point ([src/app.py:L1-L10])\n"
        "- [src/app.py:L99-L120]\n"
        "- Extra note about `startup` [src/app.py:L1-L10], [src/other.py]."
    )
    res_mixed = verify_citations(mixed, packed)
    assert res_mixed.status == CitationValiditySummaryStatus.PARTIAL_INVALID
    cleaned_mixed = apply_citation_verification(mixed, res_mixed)
    assert "[src/app.py:L1-L10]" in cleaned_mixed
    assert "[src/ghost.py:L5]" not in cleaned_mixed
    assert "[src/app.py:L99-L120]" not in cleaned_mixed
    assert "[src/other.py]" not in cleaned_mixed
    assert "Paragraph one explains `startup` [src/app.py:L1-L10] and helper." in cleaned_mixed
    assert "Paragraph two:" in cleaned_mixed
    assert "- Extra note about `startup` [src/app.py:L1-L10]." in cleaned_mixed
    assert "unverified citation" in cleaned_mixed.lower()

    # 3. All invalid -> preserves useful prose and appends honest removal note
    all_bad = "Config loads settings ([missing.py:L1-L5])."
    res_bad = verify_citations(all_bad, packed)
    assert res_bad.status == CitationValiditySummaryStatus.ALL_INVALID
    cleaned_bad = apply_citation_verification(all_bad, res_bad)
    assert cleaned_bad == (
        "Unable to verify the cited references against the supplied repository context."
    )


def test_rag_service_ask_verifies_citations_without_extra_calls_or_leaking_logs(caplog):
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["src/app.py", "src/unpacked.py"]
    payload = {
        "ids": [["c1"]],
        "documents": [["def start_app():\n    return True"]],
        "metadatas": [
            [
                {
                    "repository_id": "acme/repo",
                    "file_path": "src/app.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "start_app",
                    "chunk_type": "function",
                }
            ]
        ],
        "distances": [[0.1]],
    }
    mock_search.search.return_value = payload
    mock_search.retrieve_by_files_payload.return_value = payload

    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "system prompt"

    # Case A: Mixed valid + invalid + unpacked file
    unique_secret_phrase = "UNIQUE_GENERATED_PROSE_BODY_DO_NOT_LOG"
    rag.llm_service.generate_answer.return_value = (
        f"{unique_secret_phrase}. The function `start_app` returns true [src/app.py:L1-L2]. "
        "It checks [src/unpacked.py:L5-L9]."
    )

    with caplog.at_level(logging.INFO, logger="app.services.rag.rag_service"):
        res = rag.ask("acme/repo", "Explain src/app.py")

    ChatResponse.model_validate(res)
    assert "[src/app.py:L1-L2]" in res["answer"]
    assert "[src/unpacked.py:L5-L9]" not in res["answer"]
    assert unique_secret_phrase in res["answer"]
    assert res["sources"] == [{"file_path": "src/app.py", "language": "python"}]

    # Strictly 1 LLM call and 1 retrieval call (zero repair retries / zero extra retrieval)
    rag.llm_service.generate_answer.assert_called_once()
    assert mock_search.retrieve_by_files_payload.call_count == 1
    assert mock_search.search.call_count == 0

    # Observability logs diagnostics only, never full answer or source code
    log_text = "\n".join(r.message for r in caplog.records)
    assert "total=2 valid=1 invalid=1" in log_text
    assert "INVALID_FILE" in log_text
    assert unique_secret_phrase not in log_text
    assert "def start()" not in log_text

    # Case B: Valid-only answer remains identical
    mock_search.retrieve_by_files_payload.reset_mock()
    rag.llm_service.generate_answer.reset_mock()
    rag.llm_service.generate_answer.return_value = (
        "Entrypoint `start` returns cleanly [src/app.py:L1-L2]."
    )
    valid_res = rag.ask("acme/repo", "Explain src/app.py")
    assert valid_res["answer"] == "Entrypoint `start` returns cleanly [src/app.py:L1-L2]."
    rag.llm_service.generate_answer.assert_called_once()

    # Case C: No-citation answer remains unchanged
    rag.llm_service.generate_answer.reset_mock()
    rag.llm_service.generate_answer.return_value = "Entrypoint returns True."
    plain_res = rag.ask("acme/repo", "Explain src/app.py")
    assert plain_res["answer"] == "Entrypoint returns True."
    rag.llm_service.generate_answer.assert_called_once()


def test_build_allowed_citations_repository_identity_hardening():
    packed = _make_packed(
        [
            _unit("src/match_exact.py", 1, 5, repository_id="acme/repo"),
            _unit("src/match_case.py", 1, 5, repository_id="  ACME/Repo  "),
            _unit("src/foreign.py", 1, 5, repository_id="other/repo"),
            _unit("src/empty_repo.py", 1, 5, repository_id=""),
            _unit("src/whitespace_repo.py", 1, 5, repository_id="   \t\n "),
        ]
    )

    # Filtered by target repository: only matching non-empty repository IDs are allowed.
    scoped = build_allowed_citations(packed, repository_id="acme/repo")
    assert scoped.handles == frozenset(
        {"[src/match_exact.py:L1-L5]", "[src/match_case.py:L1-L5]"}
    )
    assert [entry.handle for entry in scoped.entries] == [
        "[src/match_exact.py:L1-L5]",
        "[src/match_case.py:L1-L5]",
    ]

    # Missing-identity and foreign-repo units must NOT authorize citations when scoped.
    ans = (
        "Valid [src/match_exact.py:L1-L5] and [src/match_case.py:L1-L5]; "
        "rejected [src/foreign.py:L1-L5], [src/empty_repo.py:L1-L5], "
        "and [src/whitespace_repo.py:L1-L5]."
    )
    verified = verify_citations(ans, packed, repository_id="acme/repo")
    assert verified.valid_citations == (
        "[src/match_exact.py:L1-L5]",
        "[src/match_case.py:L1-L5]",
    )
    statuses = {c.raw_handle: c.status for c in verified.citations}
    assert statuses["[src/foreign.py:L1-L5]"] == CitationStatus.INVALID_FILE
    assert statuses["[src/empty_repo.py:L1-L5]"] == CitationStatus.INVALID_FILE
    assert statuses["[src/whitespace_repo.py:L1-L5]"] == CitationStatus.INVALID_FILE

    # Unfiltered behavior (None or blank repository_id) remains unchanged.
    for no_filter in (None, "", "   "):
        unscoped = build_allowed_citations(packed, repository_id=no_filter)
        assert unscoped.handles == frozenset(
            {
                "[src/match_exact.py:L1-L5]",
                "[src/match_case.py:L1-L5]",
                "[src/foreign.py:L1-L5]",
                "[src/empty_repo.py:L1-L5]",
                "[src/whitespace_repo.py:L1-L5]",
            }
        )


def test_citations_are_scoped_to_canonical_repository_identity():
    canonical_repo = "acme/stock-price-prediction"
    packed = _make_packed(
        [
            _unit("src/predict.py", 10, 20, repository_id=canonical_repo),
            _unit("src/foreign.py", 1, 5, repository_id="other/stock-price-prediction"),
        ]
    )

    result = verify_citations(
        "Target evidence [src/predict.py:L10-L20]; foreign evidence [src/foreign.py:L1-L5].",
        packed,
        repository_id=canonical_repo,
    )

    assert result.valid_citations == ("[src/predict.py:L10-L20]",)
    statuses = {citation.raw_handle: citation.status for citation in result.citations}
    assert statuses["[src/predict.py:L10-L20]"] == CitationStatus.VALID
    assert statuses["[src/foreign.py:L1-L5]"] == CitationStatus.INVALID_FILE


def test_short_repository_display_name_does_not_authorize_canonical_evidence():
    packed = _make_packed(
        [
            _unit(
                "src/predict.py",
                10,
                20,
                repository_id="acme/stock-price-prediction",
            )
        ]
    )

    result = verify_citations(
        "Evidence [src/predict.py:L10-L20].",
        packed,
        repository_id="stock-price-prediction",
    )

    assert result.valid_citations == ()
    assert result.citations[0].status == CitationStatus.INVALID_FILE


def test_citation_identity_scope_preserves_file_line_and_malformed_checks():
    packed = _make_packed(
        [_unit("src/predict.py", 10, 20, repository_id="acme/stock-price-prediction")]
    )
    result = verify_citations(
        "Valid [src/predict.py:L10-L20]; wrong file [src/other.py:L10-L20]; "
        "wrong range [src/predict.py:L9-L21]; malformed [src/predict.py:L20-L10].",
        packed,
        repository_id="acme/stock-price-prediction",
    )

    statuses = {citation.raw_handle: citation.status for citation in result.citations}
    assert statuses["[src/predict.py:L10-L20]"] == CitationStatus.VALID
    assert statuses["[src/other.py:L10-L20]"] == CitationStatus.INVALID_FILE
    assert statuses["[src/predict.py:L9-L21]"] == CitationStatus.INVALID_LINE_RANGE
    assert statuses["[src/predict.py:L20-L10]"] == CitationStatus.MALFORMED


def test_rag_ask_passes_canonical_repository_identity_to_citation_verifier():
    short_name = "stock-price-prediction"
    canonical_repo = "acme/stock-price-prediction"
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["src/app.py"]
    payload = {
        "ids": [["canonical-chunk"]],
        "documents": [["def predict():\n    return 42"]],
        "metadatas": [[
            {
                "repository_id": canonical_repo,
                "file_path": "src/app.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "predict",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    mock_search.search.return_value = payload
    mock_search.retrieve_by_files_payload.return_value = payload
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "system prompt"
    rag.llm_service.generate_answer.return_value = (
        "Prediction returns the computed value [src/app.py:L1-L2]."
    )

    with patch(
        "app.services.rag.rag_service.verify_citations", wraps=verify_citations
    ) as verifier:
        response = rag.ask(
            short_name,
            "Explain src/app.py",
            repository_id=canonical_repo,
        )

    verifier.assert_called_once()
    assert verifier.call_args.kwargs["repository_id"] == canonical_repo
    assert response["answer"] == "Prediction returns the computed value [src/app.py:L1-L2]."


def test_backtick_wrapped_citations_are_verified_preserving_code_exclusions_and_nested_brackets():
    packed = _make_packed(
        [
            _unit("backend/app/main.py", 10, 25),
            _unit("package.json", None, None, language="json"),
            _unit("app/api/auth/[...nextauth]/route.ts", 1, 15, language="typescript"),
            _unit("foreign/repo.py", 1, 5, repository_id="other/repo"),
        ]
    )

    # 1. Valid plain + valid backticked + `Cite As:` backticked + nested `[...]` + code exclusions
    valid_answer = (
        "Plain [backend/app/main.py:L10-L25]. "
        "Backticked `[backend/app/main.py:L10-L25]` and `[package.json]`. "
        "Prefixed `Cite As: [backend/app/main.py:L10-L25]`. "
        "Dynamic nested `[app/api/auth/[...nextauth]/route.ts:L1-L15]` and "
        "plain nested [app/api/auth/[...nextauth]/route.ts:L1-L15]. "
        "Non-citations `items[src/fake.py:L1-L9]` and `data[config.json]` stay ignored.\n"
        "```python\n"
        "cfg = registry[src/fake.py]\n"
        "`[src/fake.py:L1-L3]`\n"
        "`Cite As: [backend/app/main.py:L99]`\n"
        "```\n"
        "See link `[src/missing.py](https://example.com)` and ref `[src/missing.py][ref1]`."
    )
    res_valid = verify_citations(valid_answer, packed, repository_id="acme/repo")
    assert res_valid.status == CitationValiditySummaryStatus.VALID
    assert res_valid.total_citation_count == 6
    assert res_valid.valid_citation_count == 6
    assert res_valid.invalid_citation_count == 0
    assert res_valid.valid_citations == (
        "[backend/app/main.py:L10-L25]",
        "[backend/app/main.py:L10-L25]",
        "[package.json]",
        "[backend/app/main.py:L10-L25]",
        "[app/api/auth/[...nextauth]/route.ts:L1-L15]",
        "[app/api/auth/[...nextauth]/route.ts:L1-L15]",
    )
    assert apply_citation_verification(valid_answer, res_valid) == valid_answer

    # 2. Invalid backtick-wrapped citations: wrong file, wrong line range, foreign repo, malformed
    invalid_answer = (
        "Valid `[package.json]`. "
        "Missing `[src/missing.py:L1-L5]`. "
        "Past EOF `Cite As: [backend/app/main.py:L36]`. "
        "Foreign `[foreign/repo.py:L1-L5]`. "
        "Malformed `[backend/app/main.py:L25-L10]` and `[ src/app.py ]`."
    )
    res_invalid = verify_citations(invalid_answer, packed, repository_id="acme/repo")
    assert res_invalid.status == CitationValiditySummaryStatus.PARTIAL_INVALID
    assert res_invalid.total_citation_count == 6
    assert res_invalid.valid_citations == ("[package.json]",)
    statuses = {c.raw_handle: c.status for c in res_invalid.citations}
    assert statuses["[package.json]"] == CitationStatus.VALID
    assert statuses["[src/missing.py:L1-L5]"] == CitationStatus.INVALID_FILE
    assert statuses["[backend/app/main.py:L36]"] == CitationStatus.INVALID_LINE_RANGE
    assert statuses["[foreign/repo.py:L1-L5]"] == CitationStatus.INVALID_FILE
    assert statuses["[backend/app/main.py:L25-L10]"] == CitationStatus.MALFORMED
    assert statuses["[ src/app.py ]"] == CitationStatus.MALFORMED

    cleaned = apply_citation_verification(invalid_answer, res_invalid)
    assert "`[package.json]`" in cleaned
    assert "missing.py" not in cleaned
    assert "main.py:L36" not in cleaned
    assert "foreign/repo.py" not in cleaned
    assert "``" not in cleaned
    assert "unverified citation" in cleaned.lower()


def test_repository_profile_allowlisting_and_isolation():
    target_profile = RepositoryProfile(
        repository_id="acme/repo",
        repository_name="repo",
        frameworks=[
            DetectedTechnology(
                name="FastAPI",
                category="backend_framework",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'fastapi'",
                    )
                ],
            ),
            DetectedTechnology(
                name="Next.js",
                category="fullstack_framework",
                evidence=[
                    EvidenceItem(source="package.json", detail="npm dependency 'next'")
                ],
            ),
        ],
        entry_points=[
            EntryPointInfo(
                path="backend/app/main.py",
                kind="api_server",
                reason="FastAPI instance",
                symbol="app",
            )
        ],
        configuration_files=["backend/requirements.txt", "package.json", "tsconfig.json"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=5,
            directory_count=2,
            files=[
                "src/app/(workspace)/layout.tsx",
                "src/app/(workspace)/stocks/[symbol]/page.tsx",
            ],
            subdirectories=[],
        ),
        file_statistics=FileStatistics(total_files=5, total_size_bytes=1000, skipped_files=0),
        readme=ReadmeSummary(),
    )
    profile_summary = format_repository_profile_summary(target_profile, max_chars=1200)

    packed = _make_packed([_unit("backend/app/main.py", 13, 32)])

    # 1. Valid profile manifest/entrypoint citations + valid packed unit range pass;
    #    fabricated line range on profile-only file and unmentioned repo files are rejected.
    answer = (
        "Backend uses FastAPI [backend/requirements.txt] with entry [backend/app/main.py] "
        "and span [backend/app/main.py:L13-L32]. "
        "Frontend uses [package.json] and [tsconfig.json] with route "
        "[src/app/(workspace)/stocks/[symbol]/page.tsx]. "
        "Fabricated line [backend/requirements.txt:L1-L10], "
        "wrong unit line [backend/app/main.py:L1-L5], "
        "and unmentioned repo file [backend/app/unmentioned.py]."
    )
    res = verify_citations(
        answer,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
    )
    assert res.valid_citations == (
        "[backend/requirements.txt]",
        "[backend/app/main.py]",
        "[backend/app/main.py:L13-L32]",
        "[package.json]",
        "[tsconfig.json]",
        "[src/app/(workspace)/stocks/[symbol]/page.tsx]",
    )
    statuses = {c.raw_handle: c.status for c in res.citations}
    assert statuses["[backend/requirements.txt:L1-L10]"] == CitationStatus.INVALID_LINE_RANGE
    assert statuses["[backend/app/main.py:L1-L5]"] == CitationStatus.INVALID_LINE_RANGE
    assert statuses["[backend/app/unmentioned.py]"] == CitationStatus.INVALID_FILE

    # 2. Foreign profile summary must NEVER allow handles for target repository
    foreign_profile = target_profile.model_copy(
        update={"repository_id": "other/repo", "repository_name": "other"}
    )
    foreign_summary = format_repository_profile_summary(foreign_profile, max_chars=1200)
    foreign_allowed = build_allowed_citations(
        None,
        repository_id="acme/repo",
        profile_summary=foreign_summary,
    )
    assert foreign_allowed.handles == frozenset()

    # 3. Malformed, control-char, bracket-corrupted, and traversal paths inside profile text
    #    are rejected; missing profile identity when scoped is rejected too.
    poisoned_summary = (
        "Repository: acme/repo\n"
        "Frameworks: BadCtrl [bad\x00.py], BadTab [bad\t.py], "
        "Traversal [../secrets.txt], BracketCorrupt [pkg[0].json], "
        "ValidOne [backend/requirements.txt]\n"
        "README ([README.md]): See bogus [unverified/from_readme_body.py]."
    )
    poison_allowed = build_allowed_citations(
        None,
        repository_id="acme/repo",
        profile_summary=poisoned_summary,
    )
    assert poison_allowed.handles == frozenset({"[backend/requirements.txt]", "[README.md]"})

    unidentified_summary = "Frameworks: FastAPI [backend/requirements.txt]"
    assert (
        build_allowed_citations(
            None,
            repository_id="acme/repo",
            profile_summary=unidentified_summary,
        ).handles
        == frozenset()
    )


def test_rag_service_ask_technology_preserves_profile_and_packed_citations():
    profile = RepositoryProfile(
        repository_id="acme/web",
        repository_name="web",
        frameworks=[
            DetectedTechnology(
                name="FastAPI",
                category="backend_framework",
                evidence=[
                    EvidenceItem(
                        source="backend/requirements.txt",
                        detail="Python dependency 'fastapi'",
                    )
                ],
            ),
            DetectedTechnology(
                name="Next.js",
                category="fullstack_framework",
                evidence=[
                    EvidenceItem(source="package.json", detail="npm dependency 'next'")
                ],
            ),
        ],
        entry_points=[
            EntryPointInfo(
                path="backend/app/main.py",
                kind="api_server",
                reason="FastAPI instance",
                symbol="app",
            )
        ],
        configuration_files=["backend/requirements.txt", "package.json", "tsconfig.json"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=4,
            directory_count=1,
            files=["backend/app/main.py"],
            subdirectories=[],
        ),
        file_statistics=FileStatistics(total_files=4, total_size_bytes=1200, skipped_files=0),
        readme=ReadmeSummary(),
    )

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = [
        "backend/app/services/__init__.py",
        "backend/app/secret_unpacked.py",
    ]
    payload = {
        "ids": [["c1"]],
        "documents": [["# services init\n__all__ = ['StockService']"]],
        "metadatas": [
            [
                {
                    "repository_id": "acme/web",
                    "file_path": "backend/app/services/__init__.py",
                    "language": "python",
                    "start_line": 9,
                    "end_line": 17,
                    "symbol_name": "",
                    "chunk_type": "module",
                }
            ]
        ],
        "distances": [[0.1]],
    }
    mock_search.search.return_value = payload
    mock_search.retrieve_by_files_payload.return_value = payload

    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = profile

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = "sys"

    # Technology query gets profile_summary -> keeps profile & packed citations cleanly
    answer = (
        "Backend runs FastAPI [backend/requirements.txt] from [backend/app/main.py] "
        "and exposes services [backend/app/services/__init__.py:L9-L17]. "
        "Frontend uses Next.js [package.json] and TypeScript [tsconfig.json]."
    )
    rag.llm_service.generate_answer.return_value = answer
    res = rag.ask("acme/web", "What technologies does this project use?")
    ChatResponse.model_validate(res)
    assert res["answer"] == answer

    # Narrow code query does NOT inject profile_summary -> profile-only handle still rejected
    rag.llm_service.generate_answer.return_value = (
        "Service module initializes [backend/app/services/__init__.py:L9-L17] "
        "per [package.json]."
    )
    narrow_res = rag.ask("acme/web", "What does StockService do?")
    assert "[backend/app/services/__init__.py:L9-L17]" in narrow_res["answer"]
    assert "[package.json]" not in narrow_res["answer"]
    assert "unverified citation" in narrow_res["answer"].lower()


def test_apply_citation_verification_cleans_cite_as_wrappers_empty_headings_and_partial_caveats():
    packed = _make_packed([_unit("src/app.py", 1, 10)])

    answer = (
        "## Architecture\n"
        "### Core Handler\n"
        "Startup initializes routing [src/app.py:L1-L10] [Cite As: [src/missing.py:L2]].\n"
        "Helper fails safely `Cite As: [src/missing2.py:L4]`.\n"
        "**Cite As:**\n"
        "- [src/missing3.py:L8]\n\n"
        "## Unverified Parent\n"
        "### Removed Refs\n"
        "- `Cite As:` `[src/missing4.py:L9]`\n\n"
        "## Empty Before Cleanup\n\n"
        "## Code Example\n"
        "```markdown\n"
        "## Untouched Heading In Fence\n"
        "[Cite As: [src/fake.py:L1]]\n"
        "```\n"
        "Plain array `data[config.json]` stays intact."
    )
    verification = verify_citations(answer, packed, repository_id="acme/repo")
    assert verification.status == CitationValiditySummaryStatus.PARTIAL_INVALID
    cleaned = apply_citation_verification(answer, verification)
    before_fence = cleaned.split("```markdown", 1)[0]

    assert "[src/app.py:L1-L10]" in before_fence
    assert "[Cite As:" not in before_fence
    assert "`Cite As:" not in before_fence
    assert "**Cite As:**" not in before_fence
    assert "missing" not in before_fence
    assert "### Removed Refs" not in cleaned
    assert "## Unverified Parent" not in cleaned
    assert "## Architecture" in cleaned
    assert "### Core Handler" in cleaned
    assert "## Empty Before Cleanup" in cleaned
    assert "## Untouched Heading In Fence" in cleaned
    assert "[Cite As: [src/fake.py:L1]]" in cleaned
    assert "`data[config.json]`" in cleaned
    assert cleaned.lower().count("unverified citation") == 1

    # Existing caveat already present -> do not duplicate
    with_existing_caveat = (
        "Startup [src/app.py:L1-L10] and [src/missing.py:L2].\n\n"
        "Note: Unverified citation references were trimmed."
    )
    res_dup = verify_citations(with_existing_caveat, packed, repository_id="acme/repo")
    cleaned_dup = apply_citation_verification(with_existing_caveat, res_dup)
    assert cleaned_dup.lower().count("unverified citation") == 1


def test_looks_like_file_path_supports_route_group_parens_and_rejects_prose():
    allowed = frozenset()
    assert _looks_like_file_path("src/app/(workspace)/layout.tsx", allowed) is True
    assert _looks_like_file_path("src/app/(workspace)/dashboard", allowed) is True
    assert (
        _looks_like_file_path("src/app/(workspace)/stocks/[symbol]/page.tsx", allowed)
        is True
    )
    assert _looks_like_file_path("app/(workspace)", allowed) is True

    # Ordinary parenthesized prose or unbalanced/empty parens must be rejected
    assert _looks_like_file_path("(see details)", allowed) is False
    assert _looks_like_file_path("(optional)", allowed) is False
    assert _looks_like_file_path("(see/above)", allowed) is False
    assert _looks_like_file_path("src/app/()/page.tsx", allowed) is False
    assert _looks_like_file_path("src/app/(unclosed/dashboard", allowed) is False

    # End-to-end verification with route-group handles and traversal rejection
    packed = _make_packed(
        [
            _unit("src/app/(workspace)/layout.tsx", 1, 20, language="typescript"),
            _unit("src/app/(workspace)/dashboard", None, None, language="typescript"),
        ]
    )
    ans = (
        "Layout [src/app/(workspace)/layout.tsx:L1-L20], "
        "group [src/app/(workspace)/dashboard], "
        "prose [(see details)] and [(optional)], "
        "traversal [../secret/(workspace)/layout.tsx]."
    )
    res = verify_citations(ans, packed, repository_id="acme/repo")
    assert res.valid_citations == (
        "[src/app/(workspace)/layout.tsx:L1-L20]",
        "[src/app/(workspace)/dashboard]",
    )
    assert res.invalid_citations == ("[../secret/(workspace)/layout.tsx]",)
    assert res.citations[-1].status == CitationStatus.MALFORMED


# ---------------------------------------------------------------------------
# Stage 3.2: Deterministic Claim-to-Evidence Alignment Tests
# ---------------------------------------------------------------------------


def test_evidence_alignment_function_claim_supported_by_cited_source():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                20,
                content="def handle_auth(token: str):\n    return verify_jwt(token)",
                symbol_name="handle_auth",
            )
        ]
    )
    ans = "The function `handle_auth` is defined in [src/auth.py:L1-L20]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert res.status == CitationValiditySummaryStatus.VALID
    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert isinstance(a, CitationEvidenceAlignment)
    assert a.status == ClaimEvidenceStatus.SUPPORTED
    assert a.cited_file == "src/auth.py"
    assert "handle_auth" in a.referenced_symbols
    assert a.evidence_found is True
    assert a.mismatched_symbols == ()
    assert res.supported_citations == ("[src/auth.py:L1-L20]",)
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ()

    # Verify standalone align_citations_with_evidence behaves identically
    direct = align_citations_with_evidence(
        ans, res.citations, packed, repository_id="acme/repo"
    )
    assert direct == res.alignments

    cleaned = apply_citation_verification(ans, res)
    assert "[src/auth.py:L1-L20]" in cleaned
    assert "unverified citation" not in cleaned.lower()


def test_evidence_alignment_function_claim_attributed_to_wrong_file():
    packed = _make_packed(
        [
            _unit(
                "src/utils.py",
                1,
                15,
                content="def format_date(d):\n    return d.isoformat()",
                symbol_name="format_date",
            ),
            _unit(
                "src/auth.py",
                1,
                20,
                content="def handle_auth(token: str):\n    return verify_jwt(token)",
                symbol_name="handle_auth",
            ),
        ]
    )
    ans = "The authentication is handled by function `handle_auth` [src/utils.py:L1-L15]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert a.status == ClaimEvidenceStatus.UNSUPPORTED
    assert a.cited_file == "src/utils.py"
    assert "handle_auth" in a.mismatched_symbols
    assert a.evidence_found is False
    assert any("auth.py" in m for m in a.other_file_matches)
    assert res.unsupported_citations == ("[src/utils.py:L1-L15]",)

    cleaned = apply_citation_verification(ans, res)
    assert "Unverified: The authentication is handled" in cleaned
    assert "[src/utils.py:L1-L15]" not in cleaned


def test_evidence_alignment_class_claim_absent_from_cited_content():
    packed = _make_packed(
        [
            _unit(
                "src/tokens.py",
                1,
                20,
                content="SECRET_KEY = 'secret'\nALGORITHM = 'HS256'",
            )
        ]
    )
    ans = "Tokens are managed by class `TokenManager` [src/tokens.py:L1-L20]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert a.status == ClaimEvidenceStatus.UNSUPPORTED
    assert a.cited_file == "src/tokens.py"
    assert "TokenManager" in a.mismatched_symbols
    assert a.other_file_matches == ()
    assert res.unsupported_citations == ("[src/tokens.py:L1-L20]",)

    cleaned = apply_citation_verification(ans, res)
    assert "Unverified:" in cleaned
    assert "[src/utils.py:L1-L15]" not in cleaned


def test_evidence_alignment_symbol_present_in_another_file_but_absent_from_cited_file():
    packed = _make_packed(
        [
            _unit("src/router.py", 1, 30, content="def get_router(): pass"),
            _unit(
                "src/service.py",
                1,
                40,
                content="class UserService:\n    def get_user(self): pass",
                symbol_name="UserService",
            ),
        ]
    )
    ans = "User operations are encapsulated by class `UserService` [src/router.py:L1-L30]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert a.status == ClaimEvidenceStatus.UNSUPPORTED
    assert "UserService" in a.mismatched_symbols
    assert "src/service.py" in a.other_file_matches
    assert res.unsupported_citations == ("[src/router.py:L1-L30]",)


def test_evidence_alignment_valid_citation_indeterminate_semantic_relationship():
    packed = _make_packed(
        [
            _unit(
                "src/overview.md",
                1,
                20,
                content="# Architecture Overview\nThis service provides core infrastructure.",
                language="markdown",
            )
        ]
    )
    ans = "The architecture provides a robust infrastructure for services [src/overview.md:L1-L20]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert a.status == ClaimEvidenceStatus.INDETERMINATE
    assert a.referenced_symbols == ()
    assert res.supported_citations == ()
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ("[src/overview.md:L1-L20]",)

    cleaned = apply_citation_verification(ans, res)
    assert cleaned == ans


def test_q23_dependency_claims_without_supported_packed_evidence_use_safe_fallback():
    packed = _make_packed(
        [
            _unit("backend/app/dependencies.py", 30, 32, content="pass"),
            _unit("backend/app/dependencies.py", 40, 42, content="pass"),
            _unit("backend/app/services/risk.py", 1, 7, content="pass"),
            _unit("backend/app/services/indicators.py", 1, 12, content="pass"),
        ]
    )
    answer = (
        "**VERIFIED Dependency Analysis**\n\n"
        "1. `PredictionService` imports `MarketDataService` "
        "[backend/app/services/prediction.py:L1-L10].\n"
        "2. `MarketDataService` is imported by `PredictionService` "
        "[backend/app/services/prediction.py:L1-L10].\n"
        "3. `IndicatorsService` is imported by `PredictionService` "
        "[backend/app/services/prediction.py:L1-L10].\n"
        "4. `RiskService` is imported by `PredictionService` "
        "[backend/app/services/prediction.py:L1-L10].\n"
        "5. `MarketDataService` imports `IndicatorsService` "
        "[backend/app/dependencies.py:L30-L32].\n"
        "6. `MarketDataService` imports `RiskService` "
        "[backend/app/dependencies.py:L40-L42].\n"
        "7. `IndicatorsService` imports `RiskService` "
        "[backend/app/dependencies.py:L30-L32].\n"
        "8. `RiskService` imports `MarketDataService` "
        "[backend/app/dependencies.py:L40-L42].\n"
        "9. `RiskService` imports `IndicatorsService` "
        "[backend/app/services/risk.py:L1-L7].\n"
        "10. `IndicatorsService` imports `RiskService` "
        "[backend/app/services/indicators.py:L1-L12].\n"
        "11. `RiskService` imports `MarketDataService` [backend/app/services/risk.py:L1-L7]."
    )

    verification = verify_citations(answer, packed, repository_id="acme/repo")

    assert verification.total_citation_count == 11
    assert verification.invalid_categories == {"INVALID_FILE": 4}
    assert verification.valid_citation_count == 7
    assert verification.supported_citations == ()
    assert apply_citation_verification(answer, verification) == (
        "Unable to verify the cited references against the supplied repository context."
    )
    assert resolve_aligned_sources(verification, packed) == []


def test_evidence_alignment_profile_only_citation_not_treated_as_code_evidence():
    profile_summary = (
        "### Repository Profile: acme/repo\n"
        "**Primary Language:** Python\n"
        "**Detected Technologies:**\n"
        "- FastAPI (framework) — evidenced by [requirements.txt]\n"
    )

    # 1. Asserting a code symbol against a profile-only citation is UNSUPPORTED
    ans_code = "The metrics are computed by function `calculate_metrics` [requirements.txt]."
    res_code = verify_citations(
        ans_code,
        _make_packed([]),
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    assert len(res_code.alignments) == 1
    assert res_code.alignments[0].status == ClaimEvidenceStatus.UNSUPPORTED
    assert "calculate_metrics" in res_code.alignments[0].mismatched_symbols
    assert res_code.unsupported_citations == ("[requirements.txt]",)

    # 2. Metadata claim matching the profile summary is SUPPORTED
    ans_meta = "The project uses FastAPI [requirements.txt]."
    res_meta = verify_citations(
        ans_meta,
        _make_packed([]),
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    assert len(res_meta.alignments) == 1
    assert res_meta.alignments[0].status == ClaimEvidenceStatus.SUPPORTED
    assert res_meta.supported_citations == ("[requirements.txt]",)


def test_evidence_alignment_multiple_claims_with_different_outcomes():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                10,
                content="def verify_token(token: str):\n    return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/utils.py",
                1,
                10,
                content="def helper():\n    return 42",
            ),
            _unit(
                "src/docs.md",
                1,
                10,
                content="# General documentation for project workflow",
                language="markdown",
            ),
        ]
    )
    ans = (
        "- Auth verification uses function `verify_token` [src/auth.py:L1-L10].\n"
        "- Extra processing uses class `MissingProcessor` [src/utils.py:L1-L10].\n"
        "- Overview details are explained in the guide [src/docs.md:L1-L10]."
    )
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert res.valid_citation_count == 3
    assert len(res.alignments) == 3
    assert res.supported_citations == ("[src/auth.py:L1-L10]",)
    assert res.unsupported_citations == ("[src/utils.py:L1-L10]",)
    assert res.indeterminate_citations == ("[src/docs.md:L1-L10]",)

    cleaned = apply_citation_verification(ans, res)
    assert "[src/auth.py:L1-L10]" in cleaned
    assert "[src/utils.py:L1-L10]" not in cleaned
    assert "[src/docs.md:L1-L10]" in cleaned


def test_evidence_alignment_markdown_and_code_examples_remain_unchanged():
    packed = _make_packed(
        [
            _unit(
                "src/math.py",
                1,
                10,
                content="def add(a, b):\n    return a + b",
                symbol_name="add",
            )
        ]
    )
    ans = (
        "Here is the function `add` [src/math.py:L1-L10]:\n\n"
        "```python\n"
        "# Example of addition:\n"
        "res = add(1, 2)  # [src/math.py:L1-L10] inside code block is ignored\n"
        "```\n\n"
        "And inline code `val = add(3, 4)` should remain untouched."
    )
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert res.valid_citation_count == 1
    assert len(res.alignments) == 1
    assert res.alignments[0].status == ClaimEvidenceStatus.SUPPORTED

    cleaned = apply_citation_verification(ans, res)
    assert "[src/math.py:L1-L10] inside code block is ignored" in cleaned
    assert "`val = add(3, 4)`" in cleaned
    assert "Here is the function `add` [src/math.py:L1-L10]:" in cleaned


def test_evidence_alignment_foreign_repository_evidence_never_used():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                20,
                content="def unrelated_func(): pass",
                repository_id="acme/repo",
            ),
            _unit(
                "src/foreign_auth.py",
                1,
                20,
                content="def handle_auth(): pass",
                repository_id="other/repo",
            ),
        ]
    )
    ans = "The function `handle_auth` is defined in [src/auth.py:L1-L20]."
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert len(res.alignments) == 1
    a = res.alignments[0]
    assert a.status == ClaimEvidenceStatus.UNSUPPORTED
    assert "handle_auth" in a.mismatched_symbols
    # Foreign repo evidence must NEVER be used or appear in other_file_matches
    assert "src/foreign_auth.py" not in a.other_file_matches
    assert res.unsupported_citations == ("[src/auth.py:L1-L20]",)


def test_evidence_alignment_existing_stage31_tests_remain_intact():
    # Verify that backtick-wrapped citations from Stage 3.1 are parsed, verified,
    # and aligned cleanly
    packed = _make_packed(
        [
            _unit(
                "src/config.py",
                1,
                15,
                content="APP_SETTINGS = {'debug': True}",
                symbol_name="APP_SETTINGS",
            )
        ]
    )
    ans = (
        "Configuration is loaded from `[src/config.py:L1-L15]` with `APP_SETTINGS`."
    )
    res = verify_citations(ans, packed, repository_id="acme/repo")

    assert res.valid_citation_count == 1
    assert res.valid_citations == ("[src/config.py:L1-L15]",)
    assert len(res.alignments) == 1
    assert res.alignments[0].status == ClaimEvidenceStatus.SUPPORTED
    assert res.supported_citations == ("[src/config.py:L1-L15]",)


def test_evidence_alignment_no_false_rejection_for_imports_aliases_and_conventions():
    packed = _make_packed(
        [
            _unit(
                "src/logger.py",
                1,
                25,
                content=(
                    "import logging\n"
                    "logger = logging.getLogger(__name__)\n"
                    "def log_err():\n"
                    "    logger.exception('err')"
                ),
            ),
            _unit(
                "src/predictor.py",
                1,
                20,
                content="class StockPredictor:\n    def predictNextDay(self, data): pass",
            ),
            _unit(
                "src/dates.py",
                1,
                15,
                content="from datetime import datetime as dt\ndef now(): return dt.utcnow()",
            ),
        ]
    )
    # 1. Dotted call
    ans1 = "The logger records failures via `logger.exception` [src/logger.py:L1-L25]."
    res1 = verify_citations(ans1, packed, repository_id="acme/repo")
    assert res1.alignments[0].status == ClaimEvidenceStatus.SUPPORTED

    # 2. Convention tolerance (snake_case vs camelCase)
    ans2 = "Prediction is computed by method `predict_next_day` [src/predictor.py:L1-L20]."
    res2 = verify_citations(ans2, packed, repository_id="acme/repo")
    assert res2.alignments[0].status == ClaimEvidenceStatus.SUPPORTED

    # 3. Aliased import symbol
    ans3 = "Current timestamp is generated using `dt` [src/dates.py:L1-L15]."
    res3 = verify_citations(ans3, packed, repository_id="acme/repo")
    assert res3.alignments[0].status == ClaimEvidenceStatus.SUPPORTED


def test_evidence_alignment_dotted_identifier_requires_structural_relationship():
    # 1. Actual auth.verify() occurrence is supported
    packed_actual = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                20,
                content=(
                    "class AuthService:\n"
                    "    def authenticate(self, req):\n"
                    "        return auth.verify(req.token)"
                ),
            )
        ]
    )
    ans_actual = "Authentication is validated via `auth.verify` [src/auth.py:L1-L20]."
    res_actual = verify_citations(ans_actual, packed_actual, repository_id="acme/repo")

    assert len(res_actual.alignments) == 1
    a_actual = res_actual.alignments[0]
    assert a_actual.status == ClaimEvidenceStatus.SUPPORTED
    assert a_actual.evidence_found is True
    assert "auth.verify" in a_actual.referenced_symbols
    assert a_actual.mismatched_symbols == ()
    assert res_actual.supported_citations == ("[src/auth.py:L1-L20]",)
    cleaned_actual = apply_citation_verification(ans_actual, res_actual)
    assert "[src/auth.py:L1-L20]" in cleaned_actual

    # 2. Separate auth and verify identifiers without dotted relationship are NOT supported
    packed_separate = _make_packed(
        [
            _unit(
                "src/tokens.py",
                1,
                20,
                content=(
                    "auth = 'bearer_scheme'\n"
                    "def verify(token):\n"
                    "    return len(token) > 0"
                ),
            )
        ]
    )
    ans_separate = "Validation is handled by `auth.verify` [src/tokens.py:L1-L20]."
    res_separate = verify_citations(
        ans_separate, packed_separate, repository_id="acme/repo"
    )

    assert len(res_separate.alignments) == 1
    a_sep = res_separate.alignments[0]
    assert a_sep.status == ClaimEvidenceStatus.UNSUPPORTED
    assert a_sep.evidence_found is False
    assert "auth.verify" in a_sep.mismatched_symbols
    assert res_separate.unsupported_citations == ("[src/tokens.py:L1-L20]",)
    cleaned_separate = apply_citation_verification(ans_separate, res_separate)
    assert "[src/tokens.py:L1-L20]" not in cleaned_separate
    assert "Unverified: Validation is handled" in cleaned_separate

    # 3. Cross-file check when auth.verify is in another file
    packed_cross = _make_packed(
        [
            _unit(
                "src/tokens.py",
                1,
                20,
                content="auth = 'bearer'\ndef verify(token): pass",
            ),
            _unit(
                "src/auth.py",
                1,
                20,
                content="def run(): auth.verify(token)",
            ),
        ]
    )
    ans_cross = "Validation is handled by `auth.verify` [src/tokens.py:L1-L20]."
    res_cross = verify_citations(ans_cross, packed_cross, repository_id="acme/repo")
    assert res_cross.alignments[0].status == ClaimEvidenceStatus.UNSUPPORTED
    assert "auth.verify" in res_cross.alignments[0].mismatched_symbols
    assert "src/auth.py" in res_cross.alignments[0].other_file_matches

    # 4. unit_symbol="authverify" or "auth_verify" without structural dotted chain
    #    must not support auth.verify
    packed_meta_only = _make_packed(
        [
            _unit(
                "src/metadata_service.py",
                1,
                20,
                content="def authverify():\n    return True",
                symbol_name="authverify",
            )
        ]
    )
    ans_meta_only = (
        "Token verification uses `auth.verify` [src/metadata_service.py:L1-L20]."
    )
    res_meta_only = verify_citations(
        ans_meta_only, packed_meta_only, repository_id="acme/repo"
    )
    assert len(res_meta_only.alignments) == 1
    assert res_meta_only.alignments[0].status == ClaimEvidenceStatus.UNSUPPORTED
    assert "auth.verify" in res_meta_only.alignments[0].mismatched_symbols
    assert res_meta_only.unsupported_citations == (
        "[src/metadata_service.py:L1-L20]",
    )

    packed_snake_meta = _make_packed(
        [
            _unit(
                "src/snake_meta.py",
                1,
                20,
                content="def auth_verify():\n    return True",
                symbol_name="auth_verify",
            )
        ]
    )
    ans_snake_meta = (
        "Token verification uses `auth.verify` [src/snake_meta.py:L1-L20]."
    )
    res_snake_meta = verify_citations(
        ans_snake_meta, packed_snake_meta, repository_id="acme/repo"
    )
    assert len(res_snake_meta.alignments) == 1
    assert res_snake_meta.alignments[0].status == ClaimEvidenceStatus.UNSUPPORTED
    assert "auth.verify" in res_snake_meta.alignments[0].mismatched_symbols
    assert res_snake_meta.unsupported_citations == (
        "[src/snake_meta.py:L1-L20]",
    )


def test_evidence_alignment_dotted_identifier_rejects_comments_and_string_literals():
    # 1. auth.verify() in single-line and multi-line comments is NOT supported
    packed_comment = _make_packed(
        [
            _unit(
                "src/comment_auth.py",
                1,
                20,
                content=(
                    "# TODO: auth.verify(token) should be called\n"
                    "/* Also check auth.verify() in block comment */\n"
                    "def authenticate(token):\n"
                    "    return True"
                ),
            )
        ]
    )
    ans_comment = "Token check uses `auth.verify` [src/comment_auth.py:L1-L20]."
    res_comment = verify_citations(
        ans_comment, packed_comment, repository_id="acme/repo"
    )
    assert len(res_comment.alignments) == 1
    a_comm = res_comment.alignments[0]
    assert a_comm.status == ClaimEvidenceStatus.UNSUPPORTED
    assert a_comm.evidence_found is False
    assert "auth.verify" in a_comm.mismatched_symbols
    assert res_comment.unsupported_citations == ("[src/comment_auth.py:L1-L20]",)
    cleaned_comment = apply_citation_verification(ans_comment, res_comment)
    assert "[src/comment_auth.py:L1-L20]" not in cleaned_comment
    assert "Unverified: Token check uses `auth.verify`." in cleaned_comment

    # 2. auth.verify() inside double or single quoted strings is NOT supported
    packed_string = _make_packed(
        [
            _unit(
                "src/string_auth.py",
                1,
                20,
                content=(
                    'LOG_MSG = "Executing auth.verify() now"\n'
                    "DOC = '''Please see auth.verify() for details'''\n"
                    "def authenticate(token):\n"
                    "    return True"
                ),
            )
        ]
    )
    ans_string = "Token check uses `auth.verify` [src/string_auth.py:L1-L20]."
    res_string = verify_citations(
        ans_string, packed_string, repository_id="acme/repo"
    )
    assert len(res_string.alignments) == 1
    a_str = res_string.alignments[0]
    assert a_str.status == ClaimEvidenceStatus.UNSUPPORTED
    assert a_str.evidence_found is False
    assert "auth.verify" in a_str.mismatched_symbols
    assert res_string.unsupported_citations == ("[src/string_auth.py:L1-L20]",)
    cleaned_string = apply_citation_verification(ans_string, res_string)
    assert "[src/string_auth.py:L1-L20]" not in cleaned_string

    # 3. Cross-file check: comment-only file does NOT provide evidence for other files
    packed_cross_comment = _make_packed(
        [
            _unit(
                "src/caller.py",
                1,
                20,
                content="def login(): return True",
            ),
            _unit(
                "src/docs.py",
                1,
                20,
                content="# Example: auth.verify(token)",
            ),
        ]
    )
    ans_caller = "Token check uses `auth.verify` [src/caller.py:L1-L20]."
    res_caller = verify_citations(
        ans_caller, packed_cross_comment, repository_id="acme/repo"
    )
    assert res_caller.alignments[0].status == ClaimEvidenceStatus.UNSUPPORTED
    assert "src/docs.py" not in res_caller.alignments[0].other_file_matches


def test_evidence_alignment_bounded_behavior_for_long_answers_and_large_contexts():
    # Build 120 context units
    units = [
        _unit(
            f"src/module_{i}.py",
            1,
            20,
            content=f"def execute_task_{i}(): pass",
            symbol_name=f"execute_task_{i}",
        )
        for i in range(120)
    ]
    packed = _make_packed(units)

    # Build answer with 120 citations
    citations_text = " ".join(
        f"Task {i} is run by `execute_task_{i}` [src/module_{i}.py:L1-L20]."
        for i in range(120)
    )

    import time
    start = time.perf_counter()
    res = verify_citations(citations_text, packed, repository_id="acme/repo")
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0  # Runs in under 2 seconds even for 120 citations
    assert res.total_citation_count == 120
    # Must be bounded by _MAX_ALIGNMENT_CITATIONS (100)
    assert len(res.alignments) <= 100
    assert len(res.supported_citations) <= 100


def test_sources_aligned_to_verified_cited_units_and_profile_manifests():
    packed = _make_packed(
        [
            _unit("src/app.py", 1, 10, content="def main(): pass", symbol_name="main"),
            _unit("src/utils.py", 1, 10, content="def helper(): pass", symbol_name="helper"),
            _unit("src/config.py", 1, 10, content="DEBUG = True", symbol_name="DEBUG"),
        ]
    )
    profile_summary = "Manifests: [package.json], [backend/requirements.txt]"

    # Case 1: Answer cites only src/app.py and profile file [package.json]
    ans_1 = "The app entry is `main` [src/app.py:L1-L10], configured via [package.json]."
    res_1 = verify_citations(
        ans_1,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_1 = resolve_aligned_sources(res_1, packed, is_aborted=False)
    assert len(sources_1) == 1
    assert sources_1[0]["file_path"] == "src/app.py"
    assert sources_1[0]["language"] == "python"

    # Case 2: Duplicate citations deduplicate preserving order
    ans_2 = (
        "The entry function `main` starts the app [src/app.py:L1-L10]. "
        "The `DEBUG` setting is configured [src/config.py:L1-L10]. "
        "Again, `main` starts the app [src/app.py:L1-L10]."
    )
    res_2 = verify_citations(
        ans_2,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_2 = resolve_aligned_sources(res_2, packed, is_aborted=False)
    assert len(sources_2) == 2
    assert sources_2[0]["file_path"] == "src/app.py"
    assert sources_2[1]["file_path"] == "src/config.py"

    # Case 3: Invalid / unsupported citations excluded from sources
    ans_3 = "Valid `main` [src/app.py:L1-L10] and missing [src/nonexistent.py:L1-L5]."
    res_3 = verify_citations(
        ans_3,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_3 = resolve_aligned_sources(res_3, packed, is_aborted=False)
    assert len(sources_3) == 1
    assert sources_3[0]["file_path"] == "src/app.py"

    # Case 4: ALL_INVALID returns sources=[]
    ans_4 = "Invalid [src/ghost.py:L1-L5]."
    res_4 = verify_citations(
        ans_4,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_4 = resolve_aligned_sources(res_4, packed, is_aborted=False)
    assert sources_4 == []

    # Case 5: Ungrounded abort returns sources=[]
    sources_5 = resolve_aligned_sources(res_1, packed, is_aborted=True)
    assert sources_5 == []

    # Case 6: Zero citations (NO_CITATIONS) falls back to packed.sources when not aborted
    ans_6 = "General answer without any citations."
    res_6 = verify_citations(
        ans_6,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_6 = resolve_aligned_sources(res_6, packed, is_aborted=False)
    assert len(sources_6) == 3
    assert [s["file_path"] for s in sources_6] == ["src/app.py", "src/utils.py", "src/config.py"]

    # Case 7: Foreign repo citations excluded
    ans_7 = "Foreign [other-repo/src/app.py:L1-L10]."
    res_7 = verify_citations(
        ans_7,
        packed,
        repository_id="acme/repo",
        profile_summary=profile_summary,
        profile_repository_id="acme/repo",
    )
    sources_7 = resolve_aligned_sources(res_7, packed, is_aborted=False)
    assert sources_7 == []


def test_footer_citation_detection_and_duplicate_handles():
    packed = _make_packed(
        [
            _unit("src/app.py", 1, 10, content="def start(): pass", symbol_name="start"),
        ]
    )
    answer_with_footer = (
        "The application initialization begins in `start` [src/app.py:L1-L10].\n\n"
        "### Cite As:\n"
        "- [src/app.py:L1-L10]"
    )
    res = verify_citations(answer_with_footer, packed, repository_id="acme/repo")
    assert res.has_footer_citations is True
    assert res.is_footer_only is False
    assert "[src/app.py:L1-L10]" in res.duplicate_citations
    assert res.duplicate_citation_count >= 1

    cleaned_ans = apply_citation_verification(answer_with_footer, res)
    assert "[src/app.py:L1-L10]" in cleaned_ans
    assert "### Cite As:" not in cleaned_ans
    assert cleaned_ans.strip() == (
        "The application initialization begins in `start` [src/app.py:L1-L10]."
    )


def test_footer_only_citations_not_treated_as_grounding_proof():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                20,
                content="def verify_token(): pass",
                symbol_name="verify_token",
            ),
        ]
    )
    footer_only_ans = (
        "The service validates incoming auth tokens securely.\n\n"
        "### Sources:\n"
        "- [src/auth.py:L1-L20]"
    )
    res = verify_citations(footer_only_ans, packed, repository_id="acme/repo")
    assert res.has_footer_citations is True
    assert res.is_footer_only is True
    assert len(res.alignments) == 1
    assert res.alignments[0].status == ClaimEvidenceStatus.INDETERMINATE
    assert "detached footer list without inline claim attachment" in res.alignments[0].reason


def test_footer_cleanup_robust_to_markdown_formatting_variations():
    packed = _make_packed(
        [_unit("src/app.py", 1, 10, content="def run(): pass", symbol_name="run")]
    )
    variations = [
        "### Cite As:\n- [src/app.py:L1-L10]",
        "**Cite As:**\n- [src/app.py:L1-L10]",
        "## Citations\n- [src/app.py:L1-L10]",
        "**Sources:**\n* [src/app.py:L1-L10]",
        "_References:_\n- [src/app.py:L1-L10]",
        "`Cite As:`\n- [src/app.py:L1-L10]",
    ]
    for footer in variations:
        ans = f"System executes `run` [src/app.py:L1-L10].\n\n{footer}"
        res = verify_citations(ans, packed, repository_id="acme/repo")
        assert res.has_footer_citations is True, f"Failed detection for {footer}"
        cleaned = apply_citation_verification(ans, res)
        assert cleaned.strip() == "System executes `run` [src/app.py:L1-L10]."


def test_code_block_and_markdown_link_preservation_stage33():
    packed = _make_packed(
        [_unit("src/main.py", 1, 5, content="def go(): pass", symbol_name="go")]
    )
    raw_answer = (
        "Here is documentation [Google](https://google.com) and indexing `data[0]`.\n\n"
        "```python\n"
        "# ### Cite As:\n"
        "# [src/main.py:L1-L5]\n"
        "code_var = arr[1]\n"
        "```\n\n"
        "Actual citation is inline [src/main.py:L1-L5]."
    )
    res = verify_citations(raw_answer, packed, repository_id="acme/repo")
    assert res.total_citation_count == 1
    assert res.has_footer_citations is False
    assert res.is_footer_only is False

    cleaned = apply_citation_verification(raw_answer, res)
    assert "[Google](https://google.com)" in cleaned
    assert "```python" in cleaned
    assert "# ### Cite As:" in cleaned
    assert "Actual citation is inline [src/main.py:L1-L5]." in cleaned


def test_clean_empty_and_duplicate_markdown_headings_preserves_fences():
    text = (
        "# Main Heading\n"
        "Introduction text.\n\n"
        "## Sub Heading\n"
        "```python\n"
        "# Comment inside code fence\n"
        "## Duplicate Sub Heading Inside Fence\n"
        "def foo():\n"
        "    return 42\n"
        "```\n\n"
        "## Empty Section 1\n\n"
        "## Empty Section 2\n"
        "* None\n\n"
        "## Valid Section\n"
        "Real content [src/main.py:L1-L5].\n\n"
        "## Valid Section\n"
        "More content under repeated heading title.\n\n"
        "## Trailing Empty\n"
    )
    cleaned = clean_empty_and_duplicate_markdown_headings(text)

    # Code fences are strictly preserved
    assert "```python" in cleaned
    assert "# Comment inside code fence" in cleaned
    assert "## Duplicate Sub Heading Inside Fence" in cleaned
    assert "def foo():" in cleaned

    # Empty sections are removed
    assert "## Empty Section 1" not in cleaned
    assert "## Empty Section 2" not in cleaned
    assert "* None" not in cleaned
    assert "## Trailing Empty" not in cleaned

    # Duplicate heading line is collapsed/removed
    assert cleaned.count("## Valid Section") == 1
    assert "Real content [src/main.py:L1-L5]." in cleaned
    assert "More content under repeated heading title." in cleaned


def test_markdown_heading_cleanup_removes_duplicates_and_empty():
    text = (
        "## Purpose\n"
        "Explains the system.\n\n"
        "## Purpose\n"
        "Additional purpose details.\n\n"
        "## Database\n"
        "- None detected\n\n"
        "### Nested Empty\n"
        "* N/A\n\n"
        "## Architecture\n"
        "### Components\n"
        "FastAPI backend and Next.js frontend.\n"
    )
    cleaned = clean_empty_and_duplicate_markdown_headings(text)

    # First Purpose kept, second duplicate heading line removed
    assert cleaned.count("## Purpose") == 1
    assert "Explains the system." in cleaned
    assert "Additional purpose details." in cleaned

    # Empty headings and placeholder items removed
    assert "## Database" not in cleaned
    assert "### Nested Empty" not in cleaned
    assert "None detected" not in cleaned

    # Non-empty parent with non-empty child kept
    assert "## Architecture" in cleaned
    assert "### Components" in cleaned
    assert "FastAPI backend and Next.js frontend." in cleaned


def test_markdown_heading_cleanup_idempotent():
    sample = (
        "# Title\n\n"
        "## Empty Section\n\n"
        "## Real Section\n"
        "Body text.\n\n"
        "## Real Section\n"
        "More body text.\n\n"
        "```markdown\n"
        "## Fenced Heading\n"
        "```\n"
    )
    run1 = clean_empty_and_duplicate_markdown_headings(sample)
    run2 = clean_empty_and_duplicate_markdown_headings(run1)
    assert run1 == run2


def test_rag_service_ask_cleans_empty_and_duplicate_headings():
    from app.services.llm.llm_service import LLMService
    from app.services.rag.rag_service import RAGService

    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["src/main.py"]
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    payload = {
        "ids": [["c1"]],
        "documents": [["def main(): pass"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "src/main.py",
                "language": "python",
                "start_line": 1,
                "end_line": 5,
                "symbol_name": "main",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    mock_search.retrieve_by_files_payload.return_value = payload

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "## Purpose\n"
        "Main entrypoint [src/main.py:L1-L5].\n\n"
        "## Purpose\n"
        "Secondary explanation.\n\n"
        "## Database\n"
        "* None\n\n"
        "## Empty\n"
    )

    res = rag.ask("acme/repo", "Explain src/main.py")
    ans = res["answer"]

    # Heading cleanup verified through RAGService.ask pipeline
    assert ans.count("## Purpose") == 1
    assert "## Database" not in ans
    assert "## Empty" not in ans
    assert "* None" not in ans
    assert "Main entrypoint [src/main.py:L1-L5]." in ans
    assert "Secondary explanation." in ans


def test_resolve_aligned_sources_single_unsupported_does_not_exclude_supported():
    u1 = _unit(
        "src/supported.py",
        1,
        10,
        content="def valid_func(): pass",
        symbol_name="valid_func",
    )
    u2 = _unit(
        "src/unsupported.py",
        1,
        10,
        content="def helper(): pass",
        symbol_name="helper",
    )
    packed = _make_packed([u1, u2])

    answer = (
        "The system provides valid_func [src/supported.py:L1-L10]. "
        "It also provides missing_symbol [src/unsupported.py:L1-L10]."
    )
    verification = verify_citations(answer, packed, repository_id="acme/repo")
    assert verification.total_citation_count == 2
    assert verification.valid_citation_count == 2
    assert len(verification.supported_citations) == 1
    assert len(verification.unsupported_citations) == 1
    assert "[src/supported.py:L1-L10]" in verification.supported_citations
    assert "[src/unsupported.py:L1-L10]" in verification.unsupported_citations

    # Filter each citation independently: supported must be kept, unsupported excluded
    sources = resolve_aligned_sources(verification, packed)
    source_paths = [s["file_path"] for s in sources]
    assert "src/supported.py" in source_paths
    assert "src/unsupported.py" not in source_paths
    assert len(sources) == 1


def test_unsupported_claim_with_valid_file_citation_is_labeled_unverified():
    packed = _make_packed(
        [_unit("src/helper.py", 1, 10, content="def helper(): pass", symbol_name="helper")]
    )
    answer = "The system provides missing_symbol [src/helper.py:L1-L10]."

    verification = verify_citations(answer, packed, repository_id="acme/repo")
    cleaned = apply_citation_verification(answer, verification)

    assert verification.valid_citation_count == 1
    assert verification.unsupported_citations
    assert "Unverified: The system provides missing_symbol." in cleaned


def test_missing_and_invalid_citations_are_handled_without_erasing_answer():
    packed = _make_packed(
        [_unit("src/helper.py", 1, 10, content="def helper(): pass", symbol_name="helper")]
    )
    no_citation = "The helper is available for callers."
    assert apply_citation_verification(
        no_citation, verify_citations(no_citation, packed, repository_id="acme/repo")
    ) == no_citation

    invalid = "The helper is available [src/ghost.py:L1-L2]."
    cleaned = apply_citation_verification(
        invalid, verify_citations(invalid, packed, repository_id="acme/repo")
    )
    assert cleaned == (
        "Unable to verify the cited references against the supplied repository context."
    )


def test_clean_headings_preserves_multiple_blank_lines_in_backtick_and_tilde_fences():
    text = (
        "# Title\n"
        "Outside paragraph 1.\n\n\n\n"
        "Outside paragraph 2.\n\n"
        "```python\n"
        "def test_func():\n\n\n\n"
        "    # 4 newlines above\n"
        "    x = 10\n"
        "```\n\n\n\n"
        "~~~bash\n"
        "echo 'start'\n\n\n\n\n"
        "echo 'end'\n"
        "~~~\n\n"
        "## Trailing\n"
        "Ending text.\n"
    )
    cleaned = clean_empty_and_duplicate_markdown_headings(text)

    # Outside newlines are collapsed to double newlines
    assert "Outside paragraph 1.\n\nOutside paragraph 2." in cleaned

    # Inside backtick fence: multiple blank lines and exact whitespace strictly preserved
    assert "def test_func():\n\n\n\n    # 4 newlines above" in cleaned

    # Inside tilde fence: multiple blank lines and exact whitespace strictly preserved
    assert "echo 'start'\n\n\n\n\necho 'end'" in cleaned


def test_heading_deduplication_preserves_identical_titles_under_different_parents():
    text = (
        "# Section Alpha\n"
        "## Overview\n"
        "Overview text for Alpha.\n\n"
        "### Details\n"
        "Alpha detail text.\n\n"
        "# Section Beta\n"
        "## Overview\n"
        "Overview text for Beta.\n\n"
        "### Details\n"
        "Beta detail text.\n"
    )
    cleaned = clean_empty_and_duplicate_markdown_headings(text)
    assert cleaned.count("## Overview") == 2
    assert cleaned.count("### Details") == 2
    assert "Overview text for Alpha." in cleaned
    assert "Overview text for Beta." in cleaned
    assert "Alpha detail text." in cleaned
    assert "Beta detail text." in cleaned


def test_heading_deduplication_removes_duplicate_siblings_under_same_parent():
    text = (
        "# Project Summary\n"
        "## Overview\n"
        "Initial overview content.\n\n"
        "### Deep Dive\n"
        "Deep dive details.\n\n"
        "## Overview\n"
        "Duplicate sibling overview with additional information.\n\n"
        "## Next Steps\n"
        "Step 1: Implementation.\n"
    )
    cleaned = clean_empty_and_duplicate_markdown_headings(text)
    # The duplicate sibling heading line is collapsed/dropped
    assert cleaned.count("## Overview") == 1
    # Both sets of content and the nested heading are preserved
    assert "Initial overview content." in cleaned
    assert "Duplicate sibling overview with additional information." in cleaned
    assert "### Deep Dive" in cleaned
    assert "## Next Steps" in cleaned


def test_clean_headings_preserves_crlf_trailing_blanks_and_unclosed_fences():
    # CRLF preservation within fenced code
    crlf_text = (
        "# Header\r\n\r\n"
        "```python\r\n"
        "def crlf_func():\r\n"
        "    return 100\r\n\r\n\r\n"
        "```\r\n\r\n"
        "Paragraph after CRLF block.\r\n"
    )
    cleaned_crlf = clean_empty_and_duplicate_markdown_headings(crlf_text)
    assert "\r\n" in cleaned_crlf
    assert "def crlf_func():\r\n    return 100\r\n\r\n\r\n```" in cleaned_crlf

    # Trailing blank lines and whitespace inside fence preserved exactly
    trailing_fence = (
        "## Code Section\n"
        "```text\n"
        "First line\n"
        "Line with trailing spaces   \n\n\n"
        "```\n\n\n\n"
        "Outside paragraph after 4 newlines.\n"
    )
    cleaned_trailing = clean_empty_and_duplicate_markdown_headings(trailing_fence)
    assert "Line with trailing spaces   \n\n\n```" in cleaned_trailing
    # Outside normalization works (collapsed from 4 to 2 newlines)
    assert "```\n\nOutside paragraph after 4 newlines." in cleaned_trailing

    # Unclosed code fence safely preserved to EOF without corruption
    unclosed = (
        "# Main\n\n"
        "```python\n"
        "def unfinished():\n"
        "    a = 1   \n\n  "
    )
    cleaned_unclosed = clean_empty_and_duplicate_markdown_headings(unclosed)
    assert "```python\ndef unfinished():\n    a = 1   \n\n  " in cleaned_unclosed


def test_markdown_fence_recognition_requires_at_least_three_characters():
    bt1 = "`"
    bt2 = "``"
    t1 = "~"
    t2 = "~~"

    text = (
        f"{bt1}\n"
        "# Empty Section 1\n"
        "* None\n\n"
        "# Valid Section 1\n"
        "Real content 1.\n\n"
        f"{bt2}\n"
        "## Empty Section 2\n"
        "- N/A\n\n"
        "## Valid Section 2\n"
        "Real content 2.\n\n"
        f"{t1}\n"
        "### Empty Section 3\n"
        "* None detected\n\n"
        "### Valid Section 3\n"
        "Real content 3.\n\n"
        f"{t2}\n"
        "#### Empty Section 4\n"
        "- Not applicable\n\n"
        "#### Valid Section 4\n"
        "Real content 4.\n\n"
        "```python\n"
        "# Empty Inside Fence Should Be Preserved\n"
        "* None\n"
        "def valid():\n"
        "    return True\n"
        "```\n\n"
        "~~~~bash\n"
        "## Also Preserved Inside 4-Tilde Fence\n"
        "- N/A\n"
        "echo 1\n"
        "~~~~~\n"
    )

    cleaned = clean_empty_and_duplicate_markdown_headings(text)

    # 1- and 2-character markers remain ordinary markdown content
    assert bt1 in cleaned
    assert bt2 in cleaned
    assert t1 in cleaned
    assert t2 in cleaned

    # Empty headings and placeholders after 1/2 markers are cleaned
    for i in range(1, 5):
        assert f"Empty Section {i}" not in cleaned
        assert f"Valid Section {i}" in cleaned
        assert f"Real content {i}." in cleaned

    # Valid 3+ character fences (including 4-tilde with 5-tilde closing) remain preserved
    assert "# Empty Inside Fence Should Be Preserved" in cleaned
    assert "## Also Preserved Inside 4-Tilde Fence" in cleaned
    assert "def valid():" in cleaned
    assert "echo 1" in cleaned

    # Idempotence check
    assert clean_empty_and_duplicate_markdown_headings(cleaned) == cleaned


def test_tilde_fence_allows_tilde_in_info_string():
    text = (
        "## Outside Empty Before\n"
        "* None\n\n"
        "## Outside Section With Code\n"
        "~~~my~custom~lang\n"
        "## Heading Inside Tilde Fence With Tilde Info\n"
        "- None\n"
        "def test(): pass\n"
        "~~~\n\n"
        "## Outside Empty After\n"
        "- N/A\n\n"
        "## Outside Valid\n"
        "Real content outside.\n"
    )

    cleaned = clean_empty_and_duplicate_markdown_headings(text)

    # Valid tilde fence with tildes in info string recognized and preserved
    assert "~~~my~custom~lang" in cleaned
    assert "## Heading Inside Tilde Fence With Tilde Info" in cleaned
    assert "- None" in cleaned
    assert "def test(): pass" in cleaned
    assert "~~~" in cleaned

    # Outside empty headings and placeholders cleaned normally
    assert "## Outside Empty Before" not in cleaned
    assert "* None" not in cleaned
    assert "## Outside Empty After" not in cleaned
    assert "- N/A" not in cleaned

    # Outside non-empty content preserved
    assert "## Outside Section With Code" in cleaned
    assert "## Outside Valid" in cleaned
    assert "Real content outside." in cleaned

    # Idempotence check
    assert clean_empty_and_duplicate_markdown_headings(cleaned) == cleaned


def test_verified_heading_with_indeterminate_valid_citation_is_downgraded():
    packed = _make_packed(
        [
            _unit(
                "src/overview.md",
                1,
                20,
                content="# Architecture Overview\nThis service provides core infrastructure.",
                language="markdown",
            )
        ]
    )
    answer = (
        "### Verified\n"
        "The architecture provides a robust infrastructure for services [src/overview.md:L1-L20]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.valid_citation_count == 1
    assert res.supported_citations == ()
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ("[src/overview.md:L1-L20]",)

    cleaned = apply_citation_verification(answer, res)
    assert cleaned == (
        "### Unverified\n"
        "Unverified: The architecture provides a robust infrastructure for services [src/overview.md:L1-L20]."
    )
    assert "Unable to verify" not in cleaned
    assert resolve_aligned_sources(res, packed) == [
        {"file_path": "src/overview.md", "language": "markdown"}
    ]


def test_plain_english_claims_align_with_domain_terms_in_cited_unit():
    packed = _make_packed(
        [
            _unit(
                "backend/app/services/market_data.py",
                10,
                25,
                content="def fetch_history(ticker):\n    return yf.download(ticker, period='1y')",
                symbol_name="fetch_history",
            ),
            _unit(
                "src/components/charts/candlestick-chart.tsx",
                15,
                30,
                content="const candles = liveSeries ?? MOCK_FALLBACK_CANDLES;",
                language="typescript",
            ),
            _unit(
                "backend/app/services/prediction.py",
                20,
                40,
                content="close_prices = history['Close'].values\nmodel.fit(X, close_prices)",
                symbol_name="predict_next_day",
            ),
        ]
    )
    answer = (
        "The service downloads historical stock prices "
        "[backend/app/services/market_data.py:L10-L25]. "
        "The frontend displays fallback mock data "
        "[src/components/charts/candlestick-chart.tsx:L15-L30]. "
        "The model uses historical closing prices "
        "[backend/app/services/prediction.py:L20-L40]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.valid_citation_count == 3
    assert res.unsupported_citations == ()
    assert "[src/components/charts/candlestick-chart.tsx:L15-L30]" in res.supported_citations
    assert "[backend/app/services/prediction.py:L20-L40]" in res.supported_citations
    # market_data unit has download + history/ticker (no 'stock'/'prices'),
    # so stays conservative INDETERMINATE and never falsely UNSUPPORTED
    assert res.unsupported_citations == ()
    assert apply_citation_verification(answer, res) == answer


def test_plain_english_claim_with_full_domain_overlap_is_supported():
    packed = _make_packed(
        [
            _unit(
                "backend/app/services/market_data.py",
                10,
                25,
                content=(
                    "def download_historical_stock_prices(ticker: str):\n"
                    "    return yf.download(ticker, period='1y')"
                ),
                symbol_name="download_historical_stock_prices",
            )
        ]
    )
    answer = (
        "The service downloads historical stock prices "
        "[backend/app/services/market_data.py:L10-L25]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.supported_citations == ("[backend/app/services/market_data.py:L10-L25]",)
    assert res.indeterminate_citations == ()
    assert res.unsupported_citations == ()


def test_generic_word_overlap_alone_does_not_establish_support():
    packed = _make_packed(
        [
            _unit(
                "src/service.py",
                1,
                10,
                content="def process_data(config):\n    return {'status': 'ok', 'value': config}",
                symbol_name="process_data",
            )
        ]
    )
    answer = (
        "The service provides default configuration and returns the main value "
        "[src/service.py:L1-L10]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.supported_citations == ()
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ("[src/service.py:L1-L10]",)


def test_mixed_supported_indeterminate_unsupported_and_invalid_citations():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/overview.md",
                1,
                10,
                content="# Overview\nCore module.",
                language="markdown",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "### Verified\n"
        "Token validation calls `verify_token` [src/auth.py:L1-L15].\n"
        "The overview describes the core setup [src/overview.md:L1-L10].\n"
        "Risk calculation uses `nonexistent_metric` [src/risk.py:L1-L10].\n"
        "Missing file check [src/ghost.py:L1-L5].\n"
        "Out of range check [src/auth.py:L99-L120]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/overview.md:L1-L10]" in res.indeterminate_citations
    assert "[src/risk.py:L1-L10]" in res.unsupported_citations
    assert res.invalid_categories == {"INVALID_FILE": 1, "INVALID_LINE_RANGE": 1}

    cleaned = apply_citation_verification(answer, res)
    assert "Unable to verify" not in cleaned
    assert "Token validation calls `verify_token` [src/auth.py:L1-L15]." in cleaned
    assert "The overview describes the core setup [src/overview.md:L1-L10]." in cleaned
    assert "Unverified: Risk calculation uses `nonexistent_metric`" in cleaned
    assert "[src/ghost.py:L1-L5]" not in cleaned
    assert "[src/auth.py:L99-L120]" not in cleaned

    sources = resolve_aligned_sources(res, packed)
    source_paths = [s["file_path"] for s in sources]
    assert source_paths == ["src/auth.py", "src/overview.md"]
    assert "src/risk.py" not in source_paths
    assert "src/ghost.py" not in source_paths
    # Status of indeterminate citation was never upgraded to supported
    assert "[src/overview.md:L1-L10]" not in res.supported_citations



def test_partial_valid_and_invalid_citation_strips_inline_verified_prefix():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            )
        ]
    )
    answer = (
        "- **VERIFIED**: `verify_token` validates tokens [src/auth.py:L1-L15].\n"
        "- **VERIFIED**: `load_secret` reads vault keys [src/missing.py:L1-L5]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.valid_citation_count == 1
    assert res.invalid_citation_count == 1

    cleaned = apply_citation_verification(answer, res)
    assert "- **VERIFIED**: `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "[src/missing.py:L1-L5]" not in cleaned
    assert "- Unverified: `load_secret` reads vault keys." in cleaned
    assert "VERIFIED**: `load_secret`" not in cleaned


def test_unsupported_claim_with_cite_as_syntax_downgrades_and_strips_verified():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "**VERIFIED**: `verify_token` validates tokens (Cite As: [src/auth.py:L1-L15]).\n"
        "**VERIFIED**: `missing_fn` computes risk (Cite As: [src/risk.py:L1-L10])."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/risk.py:L1-L10]" in res.unsupported_citations

    cleaned = apply_citation_verification(answer, res)
    assert "**VERIFIED**: `verify_token` validates tokens (Cite As: [src/auth.py:L1-L15])." in cleaned
    assert "[src/risk.py:L1-L10]" not in cleaned
    assert "Unverified: `missing_fn` computes risk." in cleaned
    assert "VERIFIED**: `missing_fn`" not in cleaned


def test_uncited_claims_under_verified_heading_are_downgraded():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            )
        ]
    )
    mixed_answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15].\n"
        "- Redis caches all user sessions for 24 hours."
    )
    res_mixed = verify_citations(mixed_answer, packed, repository_id="acme/repo")
    cleaned_mixed = apply_citation_verification(mixed_answer, res_mixed)
    assert "## VERIFIED" in cleaned_mixed
    assert "- `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned_mixed
    assert "- Unverified: Redis caches all user sessions for 24 hours." in cleaned_mixed

    uncited_only_answer = (
        "## VERIFIED\n"
        "- Redis caches all user sessions for 24 hours."
    )
    res_uncited = verify_citations(uncited_only_answer, packed, repository_id="acme/repo")
    cleaned_uncited = apply_citation_verification(uncited_only_answer, res_uncited)
    assert "## VERIFIED" not in cleaned_uncited
    assert "## Unverified" in cleaned_uncited
    assert "- Unverified: Redis caches all user sessions for 24 hours." in cleaned_uncited


def test_claim_with_multiple_citations_one_supported_and_one_invalid_preserves_claim():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            )
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15] [src/ghost.py:L1-L5]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/ghost.py:L1-L5]" in res.invalid_citations

    cleaned = apply_citation_verification(answer, res)
    assert "## VERIFIED" in cleaned
    assert "[src/ghost.py:L1-L5]" not in cleaned
    assert "- `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "Unverified: `verify_token`" not in cleaned


def test_answer_with_only_supported_claims_is_preserved_verbatim():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15].\n"
        "- **VERIFIED**: `compute_risk` returns a score [src/risk.py:L1-L10].\n"
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert res.status == CitationValiditySummaryStatus.VALID
    assert len(res.supported_citations) == 2
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ()

    assert apply_citation_verification(answer, res) == answer


def test_answer_with_only_unsupported_claims_is_rejected_or_downgraded():
    packed = _make_packed(
        [
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            )
        ]
    )
    verified_answer = (
        "## VERIFIED\n"
        "- `nonexistent_fn` computes risk [src/risk.py:L1-L10]."
    )
    res_ver = verify_citations(verified_answer, packed, repository_id="acme/repo")
    assert apply_citation_verification(verified_answer, res_ver) == (
        "Unable to verify the cited references against the supplied repository context."
    )

    plain_answer = "- `nonexistent_fn` computes risk [src/risk.py:L1-L10]."
    res_plain = verify_citations(plain_answer, packed, repository_id="acme/repo")
    cleaned_plain = apply_citation_verification(plain_answer, res_plain)
    assert "- Unverified: `nonexistent_fn` computes risk." in cleaned_plain
    assert "[src/risk.py:L1-L10]" not in cleaned_plain


def test_multiple_bullets_under_verified_heading_mixed_outcomes():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/overview.md",
                1,
                10,
                content="# Overview\nCore module.",
                language="markdown",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "### VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15].\n"
        "- The overview describes the core setup [src/overview.md:L1-L10].\n"
        "- `missing_metric` computes risk [src/risk.py:L1-L10].\n"
        "- `ghost_fn` loads secrets [src/ghost.py:L1-L5].\n"
        "- Rate limiting defaults to 100 requests per minute."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    cleaned = apply_citation_verification(answer, res)

    assert "### VERIFIED" in cleaned
    assert "- `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "- Unverified: The overview describes the core setup [src/overview.md:L1-L10]." in cleaned
    assert "- Unverified: `missing_metric` computes risk." in cleaned
    assert "- Unverified: `ghost_fn` loads secrets." in cleaned
    assert "- Unverified: Rate limiting defaults to 100 requests per minute." in cleaned



def test_same_line_supported_and_invalid_cited_claim_downgrades_only_invalid_claim():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            )
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15]. "
        "**VERIFIED**: `load_secret` reads vault [src/missing.py:L1-L5]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/missing.py:L1-L5]" in res.invalid_citations

    cleaned = apply_citation_verification(answer, res)
    assert "## VERIFIED" in cleaned
    assert "`verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "[src/missing.py:L1-L5]" not in cleaned
    assert "Unverified: `load_secret` reads vault." in cleaned
    assert "**VERIFIED**: `load_secret`" not in cleaned


def test_same_line_supported_and_indeterminate_claim_downgrades_only_indeterminate():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/overview.md",
                1,
                10,
                content="# Overview\nCore module.",
                language="markdown",
            ),
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15]. "
        "The overview describes the core setup [src/overview.md:L1-L10]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/overview.md:L1-L10]" in res.indeterminate_citations

    cleaned = apply_citation_verification(answer, res)
    assert "## VERIFIED" in cleaned
    assert "- `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "Unverified: The overview describes the core setup [src/overview.md:L1-L10]." in cleaned
    assert "Unverified: `verify_token`" not in cleaned


def test_same_line_two_supported_claims_are_preserved_verbatim():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15]. "
        "`compute_risk` returns a score [src/risk.py:L1-L10]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert len(res.supported_citations) == 2
    assert res.unsupported_citations == ()
    assert res.indeterminate_citations == ()

    assert apply_citation_verification(answer, res) == answer


def test_same_line_supported_and_unsupported_claim_downgrades_only_unsupported():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens [src/auth.py:L1-L15]. "
        "`missing_metric` computes risk [src/risk.py:L1-L10]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/risk.py:L1-L10]" in res.unsupported_citations

    cleaned = apply_citation_verification(answer, res)
    assert "## VERIFIED" in cleaned
    assert "- `verify_token` validates tokens [src/auth.py:L1-L15]." in cleaned
    assert "Unverified: `missing_metric` computes risk." in cleaned
    assert "Unverified: `verify_token`" not in cleaned


def test_same_line_comma_semicolon_and_cite_as_separators_on_mixed_claims():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            ),
            _unit(
                "src/risk.py",
                1,
                10,
                content="def compute_risk(): return 0.5",
                symbol_name="compute_risk",
            ),
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens (Cite As: [src/auth.py:L1-L15]). "
        "**VERIFIED**: `missing_metric` computes risk (Cite As: [src/risk.py:L1-L10]); "
        "`ghost_helper` caches keys [src/ghost.py:L1-L5]."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    cleaned = apply_citation_verification(answer, res)

    assert "## VERIFIED" in cleaned
    assert "`verify_token` validates tokens (Cite As: [src/auth.py:L1-L15])." in cleaned
    assert "Unverified: `missing_metric` computes risk;" in cleaned
    assert "Unverified: `ghost_helper` caches keys." in cleaned
    assert "**VERIFIED**: `missing_metric`" not in cleaned
    assert "[src/risk.py:L1-L10]" not in cleaned
    assert "[src/ghost.py:L1-L5]" not in cleaned


def test_shared_multi_citation_with_invalid_second_handle_does_not_downgrade_claim():
    packed = _make_packed(
        [
            _unit(
                "src/auth.py",
                1,
                15,
                content="def verify_token(): return True",
                symbol_name="verify_token",
            )
        ]
    )
    answer = (
        "## VERIFIED\n"
        "- `verify_token` validates tokens (Cite As: [src/auth.py:L1-L15], [src/ghost.py:L1-L5])."
    )
    res = verify_citations(answer, packed, repository_id="acme/repo")
    assert "[src/auth.py:L1-L15]" in res.supported_citations
    assert "[src/ghost.py:L1-L5]" in res.invalid_citations

    cleaned = apply_citation_verification(answer, res)
    assert "## VERIFIED" in cleaned
    assert "[src/ghost.py:L1-L5]" not in cleaned
    assert "`verify_token` validates tokens (Cite As: [src/auth.py:L1-L15])." in cleaned
    assert "Unverified: `verify_token`" not in cleaned
