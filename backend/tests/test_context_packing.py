from copy import deepcopy
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.rag.context_packer import (
    FileOmissionSummary,
    compute_context_char_budget,
    pack_context,
)
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25IndexService
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _deterministic_encoder():
    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            vec[len(text) % 32] = 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_model = MagicMock()
    fake_model.encode.side_effect = _encode
    return fake_model


def _make_search_payload(items: list[dict]) -> dict:
    return {
        "ids": [[it.get("id", f"c_{i}") for i, it in enumerate(items)]],
        "documents": [[it["doc"] for it in items]],
        "metadatas": [[it.get("meta") for it in items]],
        "distances": [[it.get("distance", 0.1 * (i + 1)) for i, it in enumerate(items)]],
        "scores": [[it.get("score", 1.0 - 0.05 * i) for i, it in enumerate(items)]],
    }


def test_stage1_context_budget_settings_and_dynamic_calculation():
    defaults = Settings()
    assert defaults.RAG_MAX_CONTEXT_CHARS == 10000
    assert defaults.RAG_MAX_MERGED_CHUNK_CHARS == 3600
    assert defaults.RAG_RESPONSE_TOKEN_RESERVE == 1536
    assert defaults.RAG_CHARS_PER_TOKEN_ESTIMATE == 2.5

    for invalid in (
        {"RAG_MAX_CONTEXT_CHARS": 50},
        {"RAG_MAX_CONTEXT_CHARS": True},
        {"RAG_MAX_MERGED_CHUNK_CHARS": 10},
        {"RAG_MAX_MERGED_CHUNK_CHARS": False},
        {"RAG_RESPONSE_TOKEN_RESERVE": 64},
        {"RAG_RESPONSE_TOKEN_RESERVE": True},
        {"RAG_CHARS_PER_TOKEN_ESTIMATE": 0.5},
        {"RAG_CHARS_PER_TOKEN_ESTIMATE": True},
    ):
        with pytest.raises(ValidationError):
            Settings(**invalid)

    # At OLLAMA_NUM_CTX=8192 with moderate prompt overhead, budget respects RAG_MAX_CONTEXT_CHARS
    budget_8k = compute_context_char_budget(
        num_ctx=8192,
        non_context_chars=2000,
        max_context_chars=10000,
        response_token_reserve=1536,
        chars_per_token=2.5,
    )
    assert budget_8k == 10000

    # At smaller OLLAMA_NUM_CTX=4096, budget dynamically shrinks below max_context_chars
    # to preserve room for system prompt + instructions + question + response reserve.
    budget_4k = compute_context_char_budget(
        num_ctx=4096,
        non_context_chars=2500,
        max_context_chars=10000,
        response_token_reserve=1536,
        chars_per_token=2.5,
    )
    assert 3000 <= budget_4k < 5000


def test_adjacent_chunks_same_file_merge_and_preserve_metadata():
    c1_lines = "\n".join(f"line_{i} = {i}" for i in range(1, 11))
    c2_lines = "\n".join(f"line_{i} = {i}" for i in range(11, 21))
    payload = _make_search_payload(
        [
            {
                "id": "c1",
                "doc": c1_lines,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "app/mod.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 10,
                    "chunk_index": 0,
                    "symbol_name": "big_fn",
                    "chunk_type": "function",
                },
            },
            {
                "id": "c2",
                "doc": c2_lines,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "app/mod.py",
                    "language": "python",
                    "start_line": 11,
                    "end_line": 20,
                    "chunk_index": 1,
                    "symbol_name": "big_fn",
                    "chunk_type": "function",
                },
            },
        ]
    )
    snapshot = deepcopy(payload)

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=5000,
    )
    assert payload == snapshot  # Original retrieval payload untouched
    assert packed.context_used == 1
    assert packed.merged_count == 1
    assert packed.units[0].start_line == 1
    assert packed.units[0].end_line == 20
    assert packed.units[0].symbol_name == "big_fn"
    assert packed.units[0].chunk_type == "function"
    assert "Lines: 1-20" in packed.formatted_context
    assert "Symbol: big_fn" in packed.formatted_context
    assert "Chunk Type: function" in packed.formatted_context
    for i in range(1, 21):
        assert f"line_{i} = {i}" in packed.formatted_context
    assert packed.sources == [{"file_path": "app/mod.py", "language": "python"}]


def test_overlapping_chunks_deduplicate_overlap_without_losing_content():
    c1_lines = "\n".join(f"stmt_{i}" for i in range(1, 11))
    c2_lines = "\n".join(f"stmt_{i}" for i in range(8, 17))
    payload = _make_search_payload(
        [
            {
                "id": "c2_higher_rank",
                "doc": c2_lines,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/service.py",
                    "language": "python",
                    "start_line": 8,
                    "end_line": 16,
                    "chunk_index": 1,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
            {
                "id": "c1_lower_rank",
                "doc": c1_lines,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/service.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 10,
                    "chunk_index": 0,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=5000,
    )
    assert packed.context_used == 1
    assert packed.merged_count == 1
    unit = packed.units[0]
    assert unit.start_line == 1
    assert unit.end_line == 16
    assert unit.content.splitlines() == [f"stmt_{i}" for i in range(1, 17)]


def test_non_adjacent_chunks_different_files_repos_and_symbols_do_not_merge():
    payload = _make_search_payload(
        [
            # Non-adjacent gap (lines 1-5 and 10-15) in file_a
            {
                "id": "na1",
                "doc": "part 1",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "file_a.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 5,
                    "chunk_index": 0,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
            {
                "id": "na2",
                "doc": "part 2",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "file_a.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 15,
                    "chunk_index": 2,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
            # Adjacent lines in same file but DIFFERENT symbols -> must stay separate
            {
                "id": "sym1",
                "doc": "def alpha():\n    return 1",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "symbols.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                    "chunk_index": 0,
                    "symbol_name": "alpha",
                    "chunk_type": "function",
                },
            },
            {
                "id": "sym2",
                "doc": "def beta():\n    return 2",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "symbols.py",
                    "language": "python",
                    "start_line": 3,
                    "end_line": 4,
                    "chunk_index": 1,
                    "symbol_name": "beta",
                    "chunk_type": "function",
                },
            },
            # Different file with continuing line range -> must NOT merge
            {
                "id": "other_file",
                "doc": "other file content",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "file_b.py",
                    "language": "python",
                    "start_line": 6,
                    "end_line": 9,
                    "chunk_index": 0,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
            # Same file path in a DIFFERENT repository -> must NEVER merge
            {
                "id": "other_repo",
                "doc": "bob file_a continuation",
                "meta": {
                    "repository_id": "bob/app",
                    "file_path": "file_a.py",
                    "language": "python",
                    "start_line": 6,
                    "end_line": 9,
                    "chunk_index": 1,
                    "symbol_name": "",
                    "chunk_type": "module",
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="alice/app",
        max_context_chars=10000,
    )
    assert packed.merged_count == 0
    assert packed.context_used == 6
    assert "Lines: 1-5" in packed.formatted_context
    assert "Lines: 10-15" in packed.formatted_context
    assert "Lines: 1-15" not in packed.formatted_context
    assert "Symbol: alpha" in packed.formatted_context
    assert "Symbol: beta" in packed.formatted_context


def test_duplicates_empty_and_missing_metadata_chunks_handled_safely():
    payload = _make_search_payload(
        [
            {"id": "empty1", "doc": "", "meta": {"file_path": "empty.py", "language": "python"}},
            {
                "id": "empty2",
                "doc": "   \n\t  ",
                "meta": {"file_path": "ws.py", "language": "python"},
            },
            {
                "id": "dup_1",
                "doc": "def repeated():\n    return 42",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "dup.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                },
            },
            {
                "id": "dup_1",  # Exact duplicate chunk_id
                "doc": "def repeated():\n    return 42",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "dup.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                },
            },
            {
                "id": "dup_1_different_id",  # Same content + same span
                "doc": "def repeated():\n    return 42",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "dup.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 2,
                },
            },
            {
                "id": "missing_meta_1",
                "doc": "orphan snippet one",
                "meta": None,
            },
            {
                "id": "missing_lines_2",
                "doc": "snippet without line numbers",
                "meta": {"file_path": "partial.py", "language": "python"},
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=5000,
    )
    assert packed.dropped_empty_count == 2
    assert packed.deduplicated_count == 2
    assert packed.context_used == 3
    assert "empty.py" not in packed.formatted_context
    assert "ws.py" not in packed.formatted_context
    assert "File: Unknown File" in packed.formatted_context
    assert packed.sources == [
        {"file_path": "dup.py", "language": "python"},
        {"file_path": "partial.py", "language": "python"},
    ]

    # All-empty chunks produce context_used=0 and empty sources without calling LLM
    rag = RAGService(search_service=MagicMock(), profile_service=MagicMock())
    rag.file_detector = MagicMock()
    rag.file_detector.analyze.return_value = MagicMock(
        is_file_specific=False,
        resolved_files=(),
        ambiguous_matches={},
        unresolved_files=(),
        symbol_identifiers=(),
    )
    rag.search_service.search.return_value = _make_search_payload(
        [{"id": "e", "doc": "   \n", "meta": {"file_path": "only_empty.py", "language": "python"}}]
    )
    rag.llm_service = MagicMock()

    res = rag.ask("acme/demo", "Explain the code")
    assert res["context_used"] == 0
    assert res["sources"] == []
    rag.llm_service.generate_answer.assert_not_called()


def test_context_budget_enforcement_and_multi_file_fairness():
    # File A has 4 ranked chunks (#0..#3) (~1.8k chars), followed by File B (#4) and File C (#5).
    # With a 1450-char budget, fair packing stops File A from consuming 100% of budget.
    body_block = "x = 1234567890\n" * 16  # 240 chars per chunk
    payload = _make_search_payload(
        [
            {
                "id": f"a_{i}",
                "doc": f"def fn_a_{i}():\n{body_block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/a.py",
                    "language": "python",
                    "start_line": i * 20 + 1,
                    "end_line": i * 20 + 17,
                    "symbol_name": f"fn_a_{i}",
                    "chunk_type": "function",
                },
            }
            for i in range(4)
        ]
        + [
            {
                "id": "b_0",
                "doc": f"def fn_b_0():\n{body_block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/b.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 17,
                    "symbol_name": "fn_b_0",
                    "chunk_type": "function",
                },
            },
            {
                "id": "c_0",
                "doc": f"def fn_c_0():\n{body_block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/c.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 17,
                    "symbol_name": "fn_c_0",
                    "chunk_type": "function",
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=1450,
    )
    assert packed.used_chars <= 1450
    assert packed.context_used == len(packed.units)
    assert packed.dropped_budget_count >= 1
    source_paths = [s["file_path"] for s in packed.sources]
    assert "src/a.py" in source_paths
    assert "src/b.py" in source_paths
    assert "src/c.py" in source_paths
    assert packed.units[0].file_path == "src/a.py"  # Highest-ranked evidence remains first

    # Any file completely excluded due to tight budget must NEVER appear in sources.
    tight = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=450,
    )
    assert tight.context_used == 1
    assert tight.sources == [{"file_path": "src/a.py", "language": "python"}]


def test_oversized_individual_chunk_truncation_and_line_range_preservation():
    # Multi-line oversized chunk: 40 lines (~1200 chars) under a 520-char budget.
    lines = [f"value_{i:02d} = compute({i})" for i in range(1, 41)]
    payload = _make_search_payload(
        [
            {
                "id": "big_1",
                "doc": "\n".join(lines),
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/huge.py",
                    "language": "python",
                    "start_line": 101,
                    "end_line": 140,
                    "symbol_name": "huge_func",
                    "chunk_type": "function",
                },
            }
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=520,
    )
    assert packed.context_used == 1
    assert packed.truncated_unit_count == 1
    assert packed.used_chars <= 520

    unit = packed.units[0]
    kept_line_count = len(unit.content.splitlines())
    assert 1 <= kept_line_count < 40
    assert unit.start_line == 101
    assert unit.end_line == 101 + kept_line_count - 1
    assert f"Lines: 101-{unit.end_line}" in packed.formatted_context
    assert "Lines: 101-140" not in packed.formatted_context
    assert f"lines {unit.end_line + 1}-140 omitted" in packed.formatted_context
    assert f"value_{kept_line_count:02d} = compute({kept_line_count})" in unit.content
    assert f"value_{kept_line_count + 1:02d} = compute" not in unit.content

    # Single huge minified line exceeding budget is safely clipped and marked truncated.
    single_mega_line = "const data = '" + ("a" * 2000) + "';"
    mega_payload = _make_search_payload(
        [
            {
                "id": "mega",
                "doc": single_mega_line,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/bundle.min.js",
                    "language": "javascript",
                    "start_line": 1,
                    "end_line": 1,
                },
            }
        ]
    )
    packed_mega = pack_context(
        search_results=mega_payload,
        default_repository="acme/demo",
        max_context_chars=380,
    )
    assert packed_mega.context_used == 1
    assert packed_mega.truncated_unit_count == 1
    assert packed_mega.used_chars <= 380
    assert "...[truncated]" in packed_mega.formatted_context
    assert packed_mega.sources == [{"file_path": "src/bundle.min.js", "language": "javascript"}]


def test_rag_targeted_single_and_multi_file_merging_and_budget_end_to_end(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_deterministic_encoder()),
    )

    repo = tmp_path / "demo_repo"
    # Build one long Python function split into overlapping chunks (`overlap_chars=60`)
    # plus a second unrelated file for multi-file targeted queries.
    long_fn_body = "\n".join(
        f"    total += step_value_{i:02d} * 2"
        for i in range(1, 20)
    )
    _write(
        repo / "backend/long_calc.py",
        f"def compute_pipeline_total() -> int:\n    total = 0\n{long_fn_body}\n    return total\n",
    )
    _write(
        repo / "backend/helper.py",
        "def format_summary(val: int) -> str:\n    return f'Summary={val}'\n",
    )

    chroma = ChromaService(
        collection_name="test_phase2d_stage1_e2e",
        upsert_batch_size=16,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=260, min_chars=40, overlap_chars=60),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    stats = indexer.index_repository(str(repo), repository_id="acme/packing")
    assert stats["chunks"] >= 4  # long_calc.py is split into multiple overlapping chunks

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(semantic_search=semantic, bm25_service=bm25)

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Pipeline computes total and formats summary."

    # 1. Targeted single-file query merges overlapping same-symbol chunks cleanly.
    single_res = rag.ask("acme/packing", "Explain backend/long_calc.py")
    assert single_res["context_used"] == 1
    assert single_res["sources"] == [{"file_path": "backend/long_calc.py", "language": "python"}]
    single_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "Context 1" in single_prompt
    assert "Context 2" not in single_prompt
    # Each overlapping line appears exactly once in prompt despite overlap_chars=60
    assert single_prompt.count("step_value_10 * 2") == 1
    assert "Lines: 1-22" in single_prompt

    # 2. Targeted multi-file query merges within each file without cross-file merge.
    multi_res = rag.ask(
        "acme/packing",
        "How do backend/long_calc.py and backend/helper.py work together?",
    )
    assert multi_res["context_used"] == 2
    assert {s["file_path"] for s in multi_res["sources"]} == {
        "backend/long_calc.py",
        "backend/helper.py",
    }
    multi_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "Context 1" in multi_prompt
    assert "Context 2" in multi_prompt
    assert "Context 3" not in multi_prompt

    # 3. Tight context budget drops lower-ranked file cleanly and excludes it from `sources`.
    # Budget allows unit 1 (~268 chars including Stage 2 `Cite As:` header) while dropping file 2.
    monkeypatch.setattr(settings, "RAG_MAX_CONTEXT_CHARS", 280)
    rag.llm_service.generate_answer.reset_mock()
    tight_res = rag.ask("acme/packing", "Explain backend/helper.py and backend/long_calc.py")
    assert tight_res["context_used"] == 1
    assert len(tight_res["sources"]) == 1
    tight_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "Context 1" in tight_prompt
    assert "Context 2" not in tight_prompt


def test_priority_files_retain_method_bodies_under_multi_file_budget():
    # Reproduce Q10: prediction.py has imports (L1-9), class header (L12),
    # __init__ (L13-14), and two overlapping predict_next_day chunks (L16-66, L56-89)
    # that merge to ~2100 formatted chars, alongside 9 secondary files filling ~8500 chars.
    # Under the old uniform pass1_file_cap (2500), low-value stubs consumed ~1057 chars
    # and predict_next_day() was skipped in Pass 1 and starved in Pass 2.
    imports_doc = "\n".join(f"import mod_{i}" for i in range(1, 10))
    init_doc = "    def __init__(self, client):\n        self.client = client"
    method_part1 = "\n".join(
        ["    def predict_next_day(self, symbol: str) -> dict:"]
        + [f"        step_{i:02d} = compute_feature(symbol, {i})" for i in range(17, 67)]
    )
    overlap_tail = [f"        step_{i:02d} = compute_feature(symbol, {i})" for i in range(56, 67)]
    tail_lines = [f"        tail_{i:02d} = refine_score({i})" for i in range(67, 89)] + [
        "        return {'symbol': symbol, 'score': tail_88}"
    ]
    method_part2 = "\n".join(overlap_tail + tail_lines)

    chunks = [
        {
            "id": "pred_imports",
            "doc": imports_doc,
            "meta": {
                "repository_id": "acme/stocks",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 1,
                "end_line": 9,
                "symbol_name": "imports",
                "chunk_type": "imports",
            },
        },
        {
            "id": "pred_class",
            "doc": "class PredictionService:",
            "meta": {
                "repository_id": "acme/stocks",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 12,
                "end_line": 12,
                "symbol_name": "PredictionService",
                "chunk_type": "class",
            },
        },
        {
            "id": "pred_init",
            "doc": init_doc,
            "meta": {
                "repository_id": "acme/stocks",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 13,
                "end_line": 14,
                "symbol_name": "PredictionService.__init__",
                "chunk_type": "method",
            },
        },
        {
            "id": "pred_method_1",
            "doc": method_part1,
            "meta": {
                "repository_id": "acme/stocks",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 16,
                "end_line": 66,
                "symbol_name": "predict_next_day",
                "chunk_type": "method",
            },
        },
        {
            "id": "pred_method_2",
            "doc": method_part2,
            "meta": {
                "repository_id": "acme/stocks",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 56,
                "end_line": 89,
                "symbol_name": "predict_next_day",
                "chunk_type": "method",
            },
        },
    ]

    for idx in range(1, 10):
        sec_body = "\n".join(
            f"const sec_{idx}_line_{j:02d} = handle_{idx}({j});" for j in range(1, 22)
        )
        chunks.append(
            {
                "id": f"sec_{idx}",
                "doc": sec_body,
                "meta": {
                    "repository_id": "acme/stocks",
                    "file_path": f"frontend/components/widget_{idx}.tsx",
                    "language": "typescript",
                    "start_line": 1,
                    "end_line": 21,
                    "symbol_name": f"Widget{idx}",
                    "chunk_type": "component",
                },
            }
        )

    payload = _make_search_payload(chunks)
    packed = pack_context(
        search_results=payload,
        default_repository="acme/stocks",
        max_context_chars=10000,
        priority_files=["backend/app/services/prediction.py"],
    )

    assert packed.used_chars <= 10000
    assert "def predict_next_day" in packed.formatted_context
    assert "[backend/app/services/prediction.py:L16-L89]" in packed.formatted_context
    secondary_sources = [
        s["file_path"]
        for s in packed.sources
        if s["file_path"].startswith("frontend/components/")
    ]
    assert len(secondary_sources) >= 2

    # Even when priority budget is much tighter than total file content, substantive
    # method bodies must beat imports and trivial headers.
    tight_prio = pack_context(
        search_results=payload,
        default_repository="acme/stocks",
        max_context_chars=3600,
        priority_files=["backend/app/services/prediction.py"],
    )
    assert tight_prio.used_chars <= 3600
    assert "def predict_next_day" in tight_prio.formatted_context
    assert "import mod_1" not in tight_prio.formatted_context
    assert any(
        s["file_path"].startswith("frontend/components/") for s in tight_prio.sources
    )


def test_priority_files_leave_room_for_secondary_files():
    large_priority_chunks = [
        {
            "id": f"prio_{i}",
            "doc": "\n".join(
                [f"def priority_worker_{i}(x: int) -> int:"]
                + [f"    val_{j} = x + {j} * 123456789" for j in range(1, 22)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/core/engine.py",
                "language": "python",
                "start_line": i * 25 + 1,
                "end_line": i * 25 + 22,
                "symbol_name": f"priority_worker_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(6)
    ]
    secondary_chunks = [
        {
            "id": f"sec_{i}",
            "doc": "\n".join(
                [f"def secondary_helper_{i}(y: int) -> int:"]
                + [f"    res_{j} = y + {j} * 987654321" for j in range(1, 14)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": f"backend/app/utils/helper_{i}.py",
                "language": "python",
                "start_line": 1,
                "end_line": 14,
                "symbol_name": f"secondary_helper_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(4)
    ]

    packed = pack_context(
        search_results=_make_search_payload(large_priority_chunks + secondary_chunks),
        default_repository="acme/demo",
        max_context_chars=4000,
        priority_files=["backend/app/core/engine.py"],
    )

    assert packed.used_chars <= 4000
    prio_chars = sum(
        len(u.content) for u in packed.units if u.file_path == "backend/app/core/engine.py"
    )
    sec_units = [u for u in packed.units if u.file_path != "backend/app/core/engine.py"]
    assert prio_chars > 0
    assert prio_chars <= int(4000 * 0.65)
    assert len(sec_units) >= 2
    assert any(s["file_path"].startswith("backend/app/utils/helper_") for s in packed.sources)


def test_multiple_priority_files_receive_fair_allocation():
    prio_a = [
        {
            "id": f"a_{i}",
            "doc": "\n".join(
                [f"def service_a_{i}(item: str) -> str:"]
                + [f"    line_{j} = f'{{item}}_{j}_{'x' * 25}'" for j in range(1, 16)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/alpha.py",
                "language": "python",
                "start_line": i * 20 + 1,
                "end_line": i * 20 + 16,
                "symbol_name": f"service_a_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(5)
    ]
    prio_b = [
        {
            "id": f"b_{i}",
            "doc": "\n".join(
                [f"def service_b_{i}(item: str) -> str:"]
                + [f"    line_{j} = f'{{item}}_{j}_{'y' * 25}'" for j in range(1, 16)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/beta.py",
                "language": "python",
                "start_line": i * 20 + 1,
                "end_line": i * 20 + 16,
                "symbol_name": f"service_b_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(5)
    ]
    sec_c = [
        {
            "id": f"c_{i}",
            "doc": f"def helper_c_{i}():\n    return '{'z' * 120}'\n",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": f"backend/app/utils/extra_{i}.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": f"helper_c_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(4)
    ]

    packed = pack_context(
        search_results=_make_search_payload(prio_a + prio_b + sec_c),
        default_repository="acme/demo",
        max_context_chars=5000,
        priority_files=[
            "backend/app/services/alpha.py",
            "backend/app/services/beta.py",
        ],
    )

    assert packed.used_chars <= 5000
    a_units = [u for u in packed.units if u.file_path == "backend/app/services/alpha.py"]
    b_units = [u for u in packed.units if u.file_path == "backend/app/services/beta.py"]
    sec_units = [u for u in packed.units if u.file_path.startswith("backend/app/utils/")]

    assert len(a_units) >= 1
    assert len(b_units) >= 1
    assert len(sec_units) >= 1

    a_chars = sum(len(u.content) for u in a_units)
    b_chars = sum(len(u.content) for u in b_units)
    assert min(a_chars, b_chars) >= max(a_chars, b_chars) * 0.4


def test_tight_budget_truncates_top_ranked_unit_before_lower_rank_fallback():
    # Reproduce Q6c: rank-0 prediction.py unit (~1050 chars) exceeds tight 407-char
    # budget while rank-1 instrument-hero.tsx (~320 chars) fits within 407 chars.
    # The top-ranked unit must be truncated rather than silently skipped.
    pred_lines = ["def predict_next_day(symbol: str, days: int = 30) -> dict:"] + [
        f"    val_{i:02d} = compute_signal(symbol, {i})" for i in range(17, 41)
    ]
    payload = _make_search_payload(
        [
            {
                "id": "q6c_top",
                "doc": "\n".join(pred_lines),
                "meta": {
                    "repository_id": "acme/stocks",
                    "file_path": "backend/app/services/prediction.py",
                    "language": "python",
                    "start_line": 16,
                    "end_line": 40,
                    "symbol_name": "predict_next_day",
                    "chunk_type": "method",
                },
            },
            {
                "id": "q6c_second",
                "doc": "export function InstrumentHero() {\n  return <section>Hero</section>;\n}",
                "meta": {
                    "repository_id": "acme/stocks",
                    "file_path": "frontend/components/instrument-hero.tsx",
                    "language": "typescript",
                    "start_line": 1,
                    "end_line": 3,
                    "symbol_name": "InstrumentHero",
                    "chunk_type": "component",
                },
            },
        ]
    )

    for prio in ((), ["backend/app/services/prediction.py"]):
        packed = pack_context(
            search_results=payload,
            default_repository="acme/stocks",
            max_context_chars=407,
            priority_files=prio,
        )
        assert packed.context_used == 1
        assert packed.used_chars <= 407
        assert packed.truncated_unit_count == 1
        assert packed.units[0].file_path == "backend/app/services/prediction.py"
        assert packed.units[0].start_line == 16
        assert packed.units[0].end_line is not None
        assert 16 <= packed.units[0].end_line < 40
        assert (
            f"[backend/app/services/prediction.py:L16-L{packed.units[0].end_line}]"
            in packed.formatted_context
        )
        assert "Note: Truncated to fit context budget" in packed.formatted_context
        assert packed.sources == [
            {"file_path": "backend/app/services/prediction.py", "language": "python"}
        ]


def test_pack_context_tracks_partial_file_budget_omissions_and_ignores_retrieval_omissions():
    # Five non-contiguous chunks of risk.py; tight budget retains chunks 0 & 1 and drops 2, 3, 4.
    # Chunks 2 (L30-L40) and 3 (L41-L55) are contiguous -> coalesce to (30, 55),
    # while chunk 4 (L70-L85) leaves a genuine gap (56-69) and stays separate.
    body_pad = "\n".join(f"    v_{k} = {k} * 123456" for k in range(1, 10))
    chunks = [
        {
            "id": "r0",
            "doc": f"def step_0():\n{body_pad}",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/risk.py",
                "language": "python",
                "start_line": 1,
                "end_line": 10,
                "symbol_name": "step_0",
                "chunk_type": "function",
            },
        },
        {
            "id": "r1",
            "doc": f"def step_1():\n{body_pad}",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/risk.py",
                "language": "python",
                "start_line": 15,
                "end_line": 24,
                "symbol_name": "step_1",
                "chunk_type": "function",
            },
        },
        {
            "id": "r2",
            "doc": f"def step_2():\n{body_pad}",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/risk.py",
                "language": "python",
                "start_line": 30,
                "end_line": 40,
                "symbol_name": "step_2",
                "chunk_type": "function",
            },
        },
        {
            "id": "r3",
            "doc": f"def step_3():\n{body_pad}",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/risk.py",
                "language": "python",
                "start_line": 38,
                "end_line": 55,
                "symbol_name": "step_3",
                "chunk_type": "function",
            },
        },
        {
            "id": "r4",
            "doc": f"def step_4():\n{body_pad}",
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/risk.py",
                "language": "python",
                "start_line": 70,
                "end_line": 85,
                "symbol_name": "step_4",
                "chunk_type": "function",
            },
        },
    ]
    payload = _make_search_payload(chunks)
    # Stage 2C.2a retrieval-stage omissions on another file must NOT leak into packing omissions.
    payload["omitted_by_file"] = {
        "backend/app/services/other.py": {
            "file_path": "backend/app/services/other.py",
            "total_chunks": 20,
            "returned_chunks": 12,
            "omitted_chunks": 8,
            "omitted_line_ranges": ((100, 180),),
            "unranged_omitted_count": 0,
        }
    }

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=860,
    )

    assert packed.context_used == 2
    assert packed.dropped_budget_count == 3
    assert ("acme/demo", "backend/app/services/other.py") not in packed.omitted_file_ranges
    assert packed.omitted_file_ranges == {
        ("acme/demo", "backend/app/services/risk.py"): ((30, 55), (70, 85))
    }
    assert len(packed.omitted_files) == 1
    summary = packed.omitted_files[0]
    assert isinstance(summary, FileOmissionSummary)
    assert summary.file_path == "backend/app/services/risk.py"
    assert summary.repository_id == "acme/demo"
    assert summary.total_candidate_chunks == 5
    assert summary.retained_chunks == 2
    assert summary.omitted_chunks == 3
    assert summary.shown_line_ranges == ((1, 10), (15, 24))
    assert summary.omitted_line_ranges == ((30, 55), (70, 85))
    assert summary.unranged_omitted_count == 0
    assert summary.all_chunks_omitted is False
    assert summary.has_inline_truncation is False


def test_pack_context_tracks_priority_allocation_partial_and_full_omissions():
    prio_alpha = [
        {
            "id": f"pa_{i}",
            "doc": "\n".join(
                [f"def alpha_fn_{i}(x: int) -> int:"]
                + [f"    line_{j} = x + {j} * 123456789" for j in range(1, 16)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/alpha.py",
                "language": "python",
                "start_line": i * 20 + 1,
                "end_line": i * 20 + 16,
                "symbol_name": f"alpha_fn_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(5)
    ]
    sec_helper = [
        {
            "id": f"sh_{i}",
            "doc": "\n".join(
                [f"def helper_fn_{i}(y: int) -> int:"]
                + [f"    val_{j} = y + {j} * 987654321" for j in range(1, 12)]
            ),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/utils/helper.py",
                "language": "python",
                "start_line": i * 15 + 1,
                "end_line": i * 15 + 12,
                "symbol_name": f"helper_fn_{i}",
                "chunk_type": "function",
            },
        }
        for i in range(4)
    ]

    # Priority cap (65% of 2200) stops alpha.py early while helper.py gets >=35%.
    packed = pack_context(
        search_results=_make_search_payload(prio_alpha + sec_helper),
        default_repository="acme/demo",
        max_context_chars=2200,
        priority_files=["backend/app/services/alpha.py"],
    )
    by_path = {s.file_path: s for s in packed.omitted_files}
    assert "backend/app/services/alpha.py" in by_path
    alpha_sum = by_path["backend/app/services/alpha.py"]
    assert alpha_sum.is_priority is True
    assert alpha_sum.total_candidate_chunks == 5
    assert 1 <= alpha_sum.retained_chunks < 5
    assert alpha_sum.retained_chunks + alpha_sum.omitted_chunks == 5
    assert alpha_sum.omitted_line_ranges

    # When tight budget leaves 0 chunks for a requested priority file (beta.py), it is reported
    # with all_chunks_omitted=True, while an unrequested 100%-dropped background file is ignored.
    prio_beta = [
        {
            "id": "pb_0",
            "doc": "def beta_fn():\n" + "\n".join(f"    b_{j} = {j} * 9999" for j in range(12)),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/services/beta.py",
                "language": "python",
                "start_line": 1,
                "end_line": 13,
                "symbol_name": "beta_fn",
                "chunk_type": "function",
            },
        }
    ]
    bg_file = [
        {
            "id": "bg_0",
            "doc": "def bg_fn():\n" + "\n".join(f"    z_{j} = {j} * 8888" for j in range(12)),
            "meta": {
                "repository_id": "acme/demo",
                "file_path": "backend/app/utils/bg.py",
                "language": "python",
                "start_line": 1,
                "end_line": 13,
                "symbol_name": "bg_fn",
                "chunk_type": "function",
            },
        }
    ]
    tight = pack_context(
        search_results=_make_search_payload(prio_alpha[:1] + prio_beta + bg_file),
        default_repository="acme/demo",
        max_context_chars=450,
        priority_files=[
            "backend/app/services/alpha.py",
            "backend/app/services/beta.py",
        ],
    )
    tight_by_path = {s.file_path: s for s in tight.omitted_files}
    assert "backend/app/services/beta.py" in tight_by_path
    assert tight_by_path["backend/app/services/beta.py"].all_chunks_omitted is True
    assert tight_by_path["backend/app/services/beta.py"].omitted_line_ranges == ((1, 13),)
    assert "backend/app/utils/bg.py" not in tight_by_path


def test_pack_context_tracks_truncated_chunk_unrepresented_lines_and_excluded_merged_tail():
    # Case 1: Single chunk L101-L140 truncated -> only unrepresented tail lines omitted.
    lines = [f"value_{i:02d} = compute({i})" for i in range(1, 41)]
    single_payload = _make_search_payload(
        [
            {
                "id": "huge_1",
                "doc": "\n".join(lines),
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/huge.py",
                    "language": "python",
                    "start_line": 101,
                    "end_line": 140,
                    "symbol_name": "huge_func",
                    "chunk_type": "function",
                },
            }
        ]
    )
    packed_single = pack_context(
        search_results=single_payload,
        default_repository="acme/demo",
        max_context_chars=520,
    )
    assert packed_single.truncated_unit_count == 1
    shown_end = packed_single.units[0].end_line
    assert shown_end is not None and 101 <= shown_end < 140
    assert len(packed_single.omitted_files) == 1
    huge_sum = packed_single.omitted_files[0]
    assert huge_sum.has_inline_truncation is True
    assert huge_sum.total_candidate_chunks == 1
    assert huge_sum.retained_chunks == 1
    assert huge_sum.omitted_chunks == 0
    assert huge_sum.shown_line_ranges == ((101, shown_end),)
    assert huge_sum.omitted_line_ranges == ((shown_end + 1, 140),)

    # Case 2: Two adjacent chunks merge (L1-L15 and L16-L30), then truncation cuts off L16-L30.
    part1 = "\n".join(f"step_{i:02d} = run_long_pipeline_stage({i})" for i in range(1, 16))
    part2 = "\n".join(f"step_{i:02d} = run_long_pipeline_stage({i})" for i in range(16, 31))
    merged_payload = _make_search_payload(
        [
            {
                "id": "m1",
                "doc": part1,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/pipeline.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 15,
                    "chunk_index": 0,
                    "symbol_name": "pipeline",
                    "chunk_type": "function",
                },
            },
            {
                "id": "m2",
                "doc": part2,
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/pipeline.py",
                    "language": "python",
                    "start_line": 16,
                    "end_line": 30,
                    "chunk_index": 1,
                    "symbol_name": "pipeline",
                    "chunk_type": "function",
                },
            },
        ]
    )
    packed_merged = pack_context(
        search_results=merged_payload,
        default_repository="acme/demo",
        max_context_chars=520,
    )
    assert packed_merged.truncated_unit_count == 1
    p_end = packed_merged.units[0].end_line
    assert p_end is not None and p_end < 16
    p_sum = packed_merged.omitted_files[0]
    assert p_sum.total_candidate_chunks == 2
    assert p_sum.retained_chunks == 1
    assert p_sum.omitted_chunks == 1  # m2 (L16-L30) was completely excluded by truncation
    assert p_sum.omitted_line_ranges == ((p_end + 1, 30),)


def test_pack_context_subtracts_covered_lines_handles_invalid_metadata_and_avoids_double_counting():
    block = "\n".join(f"    item_{i} = {i} * 12345" for i in range(1, 20))
    payload = _make_search_payload(
        [
            # Kept: L1-L20
            {
                "id": "k1",
                "doc": f"def kept_first():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 20,
                    "symbol_name": "kept_first",
                    "chunk_type": "function",
                },
            },
            # Exact duplicate of k1 by chunk_id -> deduplicated before candidate tracking
            {
                "id": "k1",
                "doc": f"def kept_first():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 20,
                    "symbol_name": "kept_first",
                    "chunk_type": "function",
                },
            },
            # Kept: non-adjacent small chunk L25-L30 (fits before remaining big dropped chunks)
            {
                "id": "k2",
                "doc": "def kept_mid():\n    return True",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 25,
                    "end_line": 30,
                    "symbol_name": "kept_mid",
                    "chunk_type": "function",
                },
            },
            # Dropped overlapping chunk covering L15-L40: subtracting L1-L20 and L25-L30
            # must yield (21, 24) and (31, 40) without reporting covered lines or bridging!
            {
                "id": "d_overlap",
                "doc": f"def dropped_big():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 15,
                    "end_line": 40,
                    "symbol_name": "dropped_big",
                    "chunk_type": "function",
                },
            },
            # Second dropped chunk covering L31-L40 -> must coalesce cleanly
            {
                "id": "d_dup_range",
                "doc": f"def dropped_dup_range():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 31,
                    "end_line": 40,
                    "symbol_name": "dropped_dup_range",
                    "chunk_type": "function",
                },
            },
            # Dropped chunk with missing line bounds
            {
                "id": "d_missing",
                "doc": f"def dropped_missing():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                },
            },
            # Dropped chunk with reversed invalid line bounds (end < start)
            {
                "id": "d_reversed",
                "doc": f"def dropped_reversed():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": 60,
                    "end_line": 50,
                    "symbol_name": "dropped_reversed",
                    "chunk_type": "function",
                },
            },
            # Dropped chunk with bool / non-positive line bounds
            {
                "id": "d_invalid",
                "doc": f"def dropped_invalid():\n{block}",
                "meta": {
                    "repository_id": "acme/demo",
                    "file_path": "src/overlap.py",
                    "language": "python",
                    "start_line": True,
                    "end_line": 0,
                    "symbol_name": "dropped_invalid",
                    "chunk_type": "function",
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/demo",
        max_context_chars=900,
    )
    assert packed.deduplicated_count == 1
    assert [u.symbol_name for u in packed.units] == ["kept_first", "kept_mid"]
    assert len(packed.omitted_files) == 1
    summary = packed.omitted_files[0]
    assert summary.total_candidate_chunks == 7  # duplicate k1 not double-counted
    assert summary.retained_chunks == 2
    assert summary.omitted_chunks == 5
    assert summary.shown_line_ranges == ((1, 20), (25, 30))
    assert summary.omitted_line_ranges == ((21, 24), (31, 40))
    assert summary.unranged_omitted_count == 3


def test_pack_context_multiple_files_deterministic_repository_scoped_omissions():
    small = "\n".join(f"x_{i} = {i}" for i in range(5))
    big = "\n".join(f"long_stmt_{i} = {i} * 987654321" for i in range(1, 20))
    # Two repositories share identical file path `src/shared.py` with opposite kept/omitted spans;
    # alice's retained L1-L10 must NOT subtract from bob's omitted L1-L10, and vice versa.
    payload = _make_search_payload(
        [
            {
                "id": "alice_shared_keep",
                "doc": f"def alice_keep():\n{small}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 10,
                    "symbol_name": "alice_keep",
                    "chunk_type": "function",
                },
            },
            {
                "id": "bob_shared_keep",
                "doc": f"def bob_keep():\n{small}",
                "meta": {
                    "repository_id": "bob/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 30,
                    "end_line": 40,
                    "symbol_name": "bob_keep",
                    "chunk_type": "function",
                },
            },
            {
                "id": "alice_extra_keep",
                "doc": f"def alice_extra():\n{small}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/alice_only.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 6,
                    "symbol_name": "alice_extra",
                    "chunk_type": "function",
                },
            },
            {
                "id": "alice_shared_drop",
                "doc": f"def alice_drop():\n{big}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 30,
                    "end_line": 40,
                    "symbol_name": "alice_drop",
                    "chunk_type": "function",
                },
            },
            {
                "id": "bob_shared_drop",
                "doc": f"def bob_drop():\n{big}",
                "meta": {
                    "repository_id": "bob/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 10,
                    "symbol_name": "bob_drop",
                    "chunk_type": "function",
                },
            },
            {
                "id": "alice_extra_drop",
                "doc": f"def alice_extra_drop():\n{big}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/alice_only.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 25,
                    "symbol_name": "alice_extra_drop",
                    "chunk_type": "function",
                },
            },
        ]
    )

    packed_a = pack_context(
        search_results=payload,
        default_repository="alice/app",
        max_context_chars=820,
    )
    packed_b = pack_context(
        search_results=payload,
        default_repository="alice/app",
        max_context_chars=820,
    )
    assert packed_a.omitted_files == packed_b.omitted_files
    assert packed_a.omitted_file_ranges == packed_b.omitted_file_ranges
    assert packed_a.omitted_file_ranges == {
        ("alice/app", "src/shared.py"): ((30, 40),),
        ("bob/app", "src/shared.py"): ((1, 10),),
        ("alice/app", "src/alice_only.py"): ((10, 25),),
    }
    assert "src/shared.py" not in packed_a.omitted_file_ranges
    assert [
        (s.repository_id, s.file_path, s.omitted_line_ranges)
        for s in packed_a.omitted_files
    ] == [
        ("alice/app", "src/shared.py", ((30, 40),)),
        ("bob/app", "src/shared.py", ((1, 10),)),
        ("alice/app", "src/alice_only.py", ((10, 25),)),
    ]


def test_pack_context_repository_scoped_priority_and_independent_omitted_file_ranges():
    small = "\n".join(f"v_{i} = {i}" for i in range(4))
    big = "\n".join(f"detail_{i} = {i} * 987654321" for i in range(1, 18))

    # Case 1: Both alice/app (default_repository) and bob/app share `src/shared.py`.
    # Priority request for `src/shared.py` under `Alice/App` (case-insensitive)
    # must mark ONLY alice/app as is_priority=True, keeping omitted_file_ranges separate.
    payload = _make_search_payload(
        [
            {
                "id": "bob_keep",
                "doc": f"def bob_keep():\n{small}",
                "meta": {
                    "repository_id": "bob/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 8,
                    "symbol_name": "bob_keep",
                    "chunk_type": "function",
                },
            },
            {
                "id": "bob_drop",
                "doc": f"def bob_drop():\n{big}",
                "meta": {
                    "repository_id": "bob/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 20,
                    "end_line": 36,
                    "symbol_name": "bob_drop",
                    "chunk_type": "function",
                },
            },
            {
                "id": "alice_keep",
                "doc": f"def alice_keep():\n{small}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 18,
                    "symbol_name": "alice_keep",
                    "chunk_type": "function",
                },
            },
            {
                "id": "alice_drop",
                "doc": f"def alice_drop():\n{big}",
                "meta": {
                    "repository_id": "alice/app",
                    "file_path": "src/shared.py",
                    "language": "python",
                    "start_line": 50,
                    "end_line": 68,
                    "symbol_name": "alice_drop",
                    "chunk_type": "function",
                },
            },
        ]
    )

    packed_1 = pack_context(
        search_results=payload,
        default_repository="Alice/App",
        max_context_chars=750,
        priority_files=["src/shared.py"],
    )
    packed_2 = pack_context(
        search_results=payload,
        default_repository="Alice/App",
        max_context_chars=750,
        priority_files=["src/shared.py"],
    )
    assert packed_1.omitted_files == packed_2.omitted_files
    assert packed_1.omitted_file_ranges == packed_2.omitted_file_ranges

    # alice/app priority file is ordered first with is_priority=True;
    # bob/app matching path keeps is_priority=False and separate ranges.
    assert [
        (s.repository_id, s.file_path, s.is_priority, s.omitted_line_ranges)
        for s in packed_1.omitted_files
    ] == [
        ("alice/app", "src/shared.py", True, ((50, 68),)),
        ("bob/app", "src/shared.py", False, ((20, 36),)),
    ]
    assert packed_1.omitted_file_ranges == {
        ("alice/app", "src/shared.py"): ((50, 68),),
        ("bob/app", "src/shared.py"): ((20, 36),),
    }

    # Case 2: If another repo's matching path is 100% dropped for tight budget,
    # it must NOT be treated as a priority file or emitted as all_chunks_omitted=True.
    tight_other_repo = pack_context(
        search_results=_make_search_payload(
            [
                {
                    "id": "alice_only",
                    "doc": f"def alice_main():\n{small}",
                    "meta": {
                        "repository_id": "alice/app",
                        "file_path": "src/shared.py",
                        "language": "python",
                        "start_line": 1,
                        "end_line": 5,
                        "symbol_name": "alice_main",
                        "chunk_type": "function",
                    },
                },
                {
                    "id": "bob_same_path",
                    "doc": f"def bob_main():\n{big}",
                    "meta": {
                        "repository_id": "bob/app",
                        "file_path": "src/shared.py",
                        "language": "python",
                        "start_line": 1,
                        "end_line": 18,
                        "symbol_name": "bob_main",
                        "chunk_type": "function",
                    },
                },
            ]
        ),
        default_repository="alice/app",
        max_context_chars=520,
        priority_files=["src/shared.py"],
    )
    assert tight_other_repo.context_used == 1
    assert tight_other_repo.units[0].repository_id == "alice/app"
    assert tight_other_repo.omitted_files == ()
    assert tight_other_repo.omitted_file_ranges == {}


def test_q3_and_q11_large_early_chunks_do_not_starve_later_relevant_files():
    large_fe_1 = "\n".join(f"const row_{i} = 'fe_item_{i}_padding_text';" for i in range(1, 70))
    large_fe_2 = "\n".join(f"const card_{i} = 'card_item_{i}_padding_text';" for i in range(1, 70))
    large_fe_3 = "\n".join(f"const bar_{i} = 'bar_item_{i}_padding_text';" for i in range(1, 70))
    router_code = "@router.get('/stock/{symbol}')\ndef get_stock(symbol: str):\n    return {}"
    pred_code = "class PredictionService:\n    def predict(self):\n        return 100.0"

    payload = _make_search_payload(
        [
            {
                "id": "fe1",
                "doc": large_fe_1,
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": "src/components/search.tsx",
                    "language": "typescript",
                    "start_line": 1,
                    "end_line": 69,
                },
            },
            {
                "id": "fe2",
                "doc": large_fe_2,
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": "src/components/hero.tsx",
                    "language": "typescript",
                    "start_line": 1,
                    "end_line": 69,
                },
            },
            {
                "id": "fe3",
                "doc": large_fe_3,
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": "src/app/page.tsx",
                    "language": "typescript",
                    "start_line": 1,
                    "end_line": 69,
                },
            },
            {
                "id": "be_router",
                "doc": router_code,
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": "backend/app/routers/stock.py",
                    "language": "python",
                    "start_line": 10,
                    "end_line": 12,
                },
            },
            {
                "id": "be_pred",
                "doc": pred_code,
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": "backend/app/services/prediction.py",
                    "language": "python",
                    "start_line": 12,
                    "end_line": 14,
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/stock",
        max_context_chars=4000,
    )
    packed_files = [u.file_path for u in packed.units]
    assert "backend/app/routers/stock.py" in packed_files
    assert "backend/app/services/prediction.py" in packed_files
    assert packed.used_chars <= 4000
    # Any truncated early unit must keep exact line-count consistency
    for u in packed.units:
        if u.truncated and u.start_line is not None and u.end_line is not None:
            assert len(u.content.splitlines()) == (u.end_line - u.start_line + 1)


def test_pack_context_exclusion_diagnostics_and_boundary_conditions():
    payload = _make_search_payload(
        [
            {
                "id": "empty_1",
                "doc": "   \n",
                "meta": {"repository_id": "acme/repo", "file_path": "src/empty.py"},
            },
            {
                "id": "dup_1",
                "doc": "def a():\n    return 1",
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/a.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            },
            {
                "id": "dup_1",
                "doc": "def a():\n    return 1",
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/a.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            },
            {
                "id": "adj_2",
                "doc": "def b():\n    return 2",
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/a.py",
                    "start_line": 3,
                    "end_line": 4,
                },
            },
            {
                "id": "bad_meta",
                "doc": "def c():\n    return 3",
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/c.py",
                    "start_line": 10,
                    "end_line": 5,
                },
            },
            {
                "id": "too_big",
                "doc": "\n".join(f"x_{i} = {i}" for i in range(40)),
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/big.py",
                    "start_line": 1,
                    "end_line": 40,
                },
            },
        ]
    )

    packed = pack_context(
        search_results=payload,
        default_repository="acme/repo",
        max_context_chars=350,
    )
    reasons = {r.reason for r in packed.exclusion_records}
    assert "empty" in reasons
    assert "duplicate" in reasons
    assert "merged" in reasons
    assert "invalid_metadata" in reasons
    assert reasons & {"budget", "unit_size_limit"}
    assert packed.used_chars <= 350

    # Exact budget boundary vs 1 character below
    unit_payload = _make_search_payload(
        [
            {
                "id": "u1",
                "doc": "def exact():\n    return 42",
                "meta": {
                    "repository_id": "acme/repo",
                    "file_path": "src/exact.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            }
        ]
    )
    full = pack_context(
        search_results=unit_payload,
        default_repository="acme/repo",
        max_context_chars=1000,
    )
    exact_fit = pack_context(
        search_results=unit_payload,
        default_repository="acme/repo",
        max_context_chars=full.used_chars,
    )
    assert exact_fit.context_used == 1
    assert exact_fit.units[0].truncated is False

    one_char_less = pack_context(
        search_results=unit_payload,
        default_repository="acme/repo",
        max_context_chars=full.used_chars - 1,
    )
    assert one_char_less.used_chars <= full.used_chars - 1


def _make_q18_like_payload():
    shared_56_66 = [
        "    # line 56: shared prep",
        "    # line 57: shared prep",
        "    model = RandomForestRegressor(n_estimators=100, random_state=42)",
        "    model.fit(X, y)",
    ] + [f"    # line {ln}: post fit" for ln in range(60, 67)]
    lines_16_66 = [f"    # line {ln}: feature prep" for ln in range(16, 56)] + shared_56_66
    lines_56_89 = shared_56_66 + [f"    # line {ln}: return payload" for ln in range(67, 90)]

    items = [
        {
            "id": "pred_16_66",
            "doc": "\n".join(lines_16_66),
            "meta": {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 16,
                "end_line": 66,
                "symbol_name": "PredictionService.predict_next_day",
                "chunk_type": "method",
            },
        },
        {
            "id": "pred_56_89",
            "doc": "\n".join(lines_56_89),
            "meta": {
                "repository_id": "acme/stock",
                "file_path": "backend/app/services/prediction.py",
                "language": "python",
                "start_line": 56,
                "end_line": 89,
                "symbol_name": "PredictionService.predict_next_day",
                "chunk_type": "method",
            },
        },
    ]
    for i in range(1, 12):
        pad = "\n".join(f"    val_{j:02d} = compute_metric({j})" for j in range(1, 15))
        items.append(
            {
                "id": f"other_{i}",
                "doc": f"def helper_{i}():\n{pad}\n    return {i}",
                "meta": {
                    "repository_id": "acme/stock",
                    "file_path": f"backend/app/services/other_{i}.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 16,
                    "symbol_name": f"helper_{i}",
                    "chunk_type": "function",
                },
            }
        )
    return _make_search_payload(items)


def test_q18_stage1_truncated_tail_with_model_fit_is_backfilled_with_exact_lines():
    payload = _make_q18_like_payload()
    packed = pack_context(
        search_results=payload,
        default_repository="acme/stock",
        max_context_chars=10000,
    )
    assert packed.used_chars <= 10000
    assert packed.merged_count == 1
    assert "model.fit(X, y)" in packed.formatted_context
    assert "RandomForestRegressor" in packed.formatted_context

    pred_units = [
        u for u in packed.units if u.file_path == "backend/app/services/prediction.py"
    ]
    assert len(pred_units) == 2
    head, tail = pred_units[0], pred_units[1]
    assert head.start_line == 16
    assert head.end_line is not None
    assert tail.start_line == head.end_line + 1
    assert tail.end_line is not None and 59 <= tail.end_line <= 89
    # No duplicate lines between head and tail, and line 59 (model.fit) is inside tail
    assert any(
        u.start_line is not None and u.end_line is not None and u.start_line <= 59 <= u.end_line
        for u in pred_units
        if "model.fit(X, y)" in u.content
    )
    for u in pred_units:
        assert len(u.content.splitlines()) == (u.end_line - u.start_line + 1)


def test_q18_omitted_tail_backfill_is_deterministic_and_budget_bounded():
    payload = _make_q18_like_payload()
    r1 = pack_context(
        search_results=payload,
        default_repository="acme/stock",
        max_context_chars=10000,
    )
    r2 = pack_context(
        search_results=payload,
        default_repository="acme/stock",
        max_context_chars=10000,
    )
    assert r1.formatted_context == r2.formatted_context
    assert r1.units == r2.units

    # Under a tight budget where tail does not fit, budget must still be strictly respected.
    tight = pack_context(
        search_results=payload,
        default_repository="acme/stock",
        max_context_chars=2400,
    )
    assert tight.used_chars <= 2400
    assert tight.context_used >= 1
