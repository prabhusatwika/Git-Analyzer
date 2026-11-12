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
