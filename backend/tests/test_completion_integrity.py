from collections import deque
from unittest.mock import MagicMock

import pytest

from app.schemas.chat import ChatResponse
from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag import rag_service as rag_module
from app.services.rag.rag_service import (
    RAGService,
    _safe_generate_completion,
)


class _SequenceLLM:
    SYSTEM_PROMPT = "system grounding prompt"
    num_ctx = 8192

    def __init__(self, completions):
        self.completions = deque(completions)
        self.calls = []

    def generate_completion(self, prompt, max_tokens=None):
        self.calls.append((prompt, max_tokens))
        return self.completions.popleft()


def _completion(text, status, *, reason=None):
    return LLMCompletion(
        text=text,
        provider="ollama",
        model="llama3.2",
        finish_reason=reason,
        status=status,
    )


def test_normal_completion_does_not_trigger_recovery():
    llm = _SequenceLLM([_completion("Complete answer.", CompletionStatus.COMPLETED, reason="stop")])

    result = _safe_generate_completion(llm, "Original evidence", max_tokens=100)

    assert result.text == "Complete answer."
    assert result.response_status is None
    assert len(llm.calls) == 1


def test_output_limit_continues_once_without_duplicate_text_or_losing_citations():
    llm = _SequenceLLM(
        [
            _completion(
                "Entrypoint evidence [src/app.py:L1-L2]. Next section is",
                CompletionStatus.OUTPUT_LIMIT,
                reason="length",
            ),
            _completion(
                "Next section is complete [src/app.py:L1-L2].",
                CompletionStatus.COMPLETED,
                reason="stop",
            ),
        ]
    )

    result = _safe_generate_completion(
        llm, "Repository acme/repo evidence: src/app.py lines 1-2", max_tokens=100
    )

    assert len(llm.calls) == 2
    assert llm.calls[1][1] == 100
    assert "ORIGINAL REQUEST AND EVIDENCE" in llm.calls[1][0]
    assert "acme/repo" in llm.calls[1][0]
    assert "PREVIOUS ANSWER" in llm.calls[1][0]
    assert result.text.count("Next section is") == 1
    assert result.text.count("[src/app.py:L1-L2]") == 2
    assert result.response_status is None
    assert result.retry_count == 1


def test_recovery_stops_after_one_retry_and_marks_response_incomplete():
    llm = _SequenceLLM(
        [
            _completion("First partial", CompletionStatus.OUTPUT_LIMIT, reason="length"),
            _completion(" still partial", CompletionStatus.OUTPUT_LIMIT, reason="length"),
        ]
    )

    result = _safe_generate_completion(llm, "Evidence", max_tokens=100)

    assert len(llm.calls) == 2
    assert result.response_status == "incomplete"
    assert result.retry_count == 1
    assert result.text == "First partial still partial"


def test_unknown_or_empty_recovery_does_not_mark_initial_cutoff_complete():
    for retry in (
        _completion("maybe finished", CompletionStatus.UNKNOWN),
        _completion("", CompletionStatus.EMPTY),
    ):
        llm = _SequenceLLM(
            [_completion("Partial answer", CompletionStatus.OUTPUT_LIMIT), retry]
        )
        result = _safe_generate_completion(llm, "Evidence", max_tokens=100)
        assert result.response_status == "incomplete"
        assert len(llm.calls) == 2


def test_recovery_is_skipped_when_prompt_would_exceed_context_safety_margin():
    llm = _SequenceLLM(
        [_completion("Partial answer", CompletionStatus.OUTPUT_LIMIT, reason="length")]
    )
    llm.num_ctx = 256

    result = _safe_generate_completion(llm, "evidence " * 1000, max_tokens=100)

    assert len(llm.calls) == 1
    assert result.response_status == "incomplete"


def test_legacy_string_callers_remain_supported():
    llm = MagicMock()
    llm.generate_answer.return_value = "Legacy response"

    result = _safe_generate_completion(llm, "prompt", max_tokens=50)

    assert result.text == "Legacy response"
    assert result.response_status is None
    llm.generate_answer.assert_called_once_with("prompt", max_tokens=50)


def test_instance_level_generate_answer_override_remains_supported():
    llm = LLMService()
    llm.generate_answer = MagicMock(return_value="Overridden legacy answer")

    result = _safe_generate_completion(llm, "prompt", max_tokens=50)

    assert result.text == "Overridden legacy answer"
    llm.generate_answer.assert_called_once_with("prompt", max_tokens=50)


def test_unknown_and_empty_completion_statuses_are_explicit():
    for completion, expected in (
        (_completion("uncertain", CompletionStatus.UNKNOWN), "unknown"),
        (_completion("", CompletionStatus.EMPTY), "empty"),
    ):
        result = _safe_generate_completion(_SequenceLLM([completion]), "evidence")
        assert result.response_status == expected


def test_chat_response_serializes_non_normal_completion_status_additively():
    response = ChatResponse(
        answer="Partial answer",
        context_used=1,
        sources=[{"file_path": "src/app.py", "language": "python"}],
        completion_status="incomplete",
    )

    assert response.model_dump(exclude_none=True)["completion_status"] == "incomplete"
    assert "completion_status" not in ChatResponse(
        answer="Complete answer", context_used=0, sources=[]
    ).model_dump(exclude_none=True)


def test_provider_error_is_not_mislabeled_as_a_completion():
    class FailedLLM:
        def generate_completion(self, prompt, max_tokens=None):
            raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        _safe_generate_completion(FailedLLM(), "evidence", max_tokens=10)

    provider_result = LLMCompletion(
        text="",
        provider="ollama",
        model="llama3.2",
        finish_reason=None,
        status=CompletionStatus.PROVIDER_ERROR,
        error=RuntimeError("provider unavailable"),
    )
    classified = _safe_generate_completion(
        _SequenceLLM([provider_result]), "evidence", max_tokens=10
    )
    assert classified.response_status == "error"
    assert "provider unavailable" in classified.text


def test_recovered_answer_still_passes_through_citation_verification(monkeypatch):
    payload = {
        "ids": [["c1"]],
        "documents": [["def start():\n    return True"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "src/app.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "start",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    search = MagicMock()
    search.list_indexed_files.return_value = ["src/app.py"]
    search.search.return_value = payload
    search.retrieve_by_files_payload.return_value = payload
    profile = MagicMock()
    profile.load_profile.return_value = None

    rag = RAGService(search_service=search, profile_service=profile)
    rag.llm_service = _SequenceLLM(
        [
            _completion(
                "Entrypoint works [src/app.py:L1-L2]. The next point is",
                CompletionStatus.OUTPUT_LIMIT,
                reason="length",
            ),
            _completion(
                "The next point is verified [src/app.py:L1-L2].",
                CompletionStatus.COMPLETED,
                reason="stop",
            ),
        ]
    )
    verified_answers = []
    actual_verify = rag_module.verify_citations

    def verify_spy(answer, *args, **kwargs):
        verified_answers.append(answer)
        return actual_verify(answer, *args, **kwargs)

    monkeypatch.setattr(rag_module, "verify_citations", verify_spy)
    result = rag.ask("acme/repo", "Explain src/app.py", repository_id="acme/repo")

    assert len(verified_answers) == 1
    assert "The next point is verified" in verified_answers[0]
    assert "[src/app.py:L1-L2]" in result["answer"]
    assert result["sources"] == [{"file_path": "src/app.py", "language": "python"}]
    assert "completion_status" not in result


def test_continuation_provider_error_or_timeout_preserves_partial_as_incomplete():
    err_completion = LLMCompletion(
        text="",
        provider="ollama",
        model="llama3.2",
        finish_reason="timeout",
        status=CompletionStatus.PROVIDER_ERROR,
        error=TimeoutError("continuation timed out"),
    )
    llm = _SequenceLLM(
        [
            _completion("Partial answer.", CompletionStatus.OUTPUT_LIMIT, reason="length"),
            err_completion,
        ]
    )
    result = _safe_generate_completion(llm, "Evidence", max_tokens=900)
    assert result.text == "Partial answer."
    assert result.response_status == "incomplete"
    assert result.retry_count == 1
    assert len(llm.calls) == 2


def test_continuation_skipped_when_remaining_time_budget_is_exhausted():
    class SlowInitialLLM:
        SYSTEM_PROMPT = "system"
        num_ctx = 8192

        def __init__(self):
            self.calls = 0

        def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
            self.calls += 1
            return _completion("Partial answer.", CompletionStatus.OUTPUT_LIMIT, reason="length")

    llm = SlowInitialLLM()
    result = _safe_generate_completion(
        llm,
        "Evidence",
        max_tokens=900,
        total_timeout_seconds=10.0,
    )
    assert llm.calls == 1
    assert result.text == "Partial answer."
    assert result.response_status == "incomplete"
    assert result.retry_count == 0


def test_merge_continuation_deduplicates_repeated_heading_and_bullet_lines():
    prev = "## Summary\n- First point [src/app.py:L1-L5]."
    cont = "- First point [src/app.py:L1-L5].\n- Second point [src/app.py:L6-L10]."
    merged = rag_module._merge_continuation(prev, cont)
    assert merged.count("First point") == 1
    assert "Second point [src/app.py:L6-L10]." in merged


def test_rag_ask_uses_controlled_ollama_max_tokens_budget(monkeypatch):
    payload = {
        "ids": [["c1"]],
        "documents": [["def start():\n    return True"]],
        "metadatas": [[
            {
                "repository_id": "acme/repo",
                "file_path": "src/app.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "symbol_name": "start",
                "chunk_type": "function",
            }
        ]],
        "distances": [[0.1]],
    }
    search = MagicMock()
    search.list_indexed_files.return_value = ["src/app.py"]
    search.search.return_value = payload
    search.retrieve_by_files_payload.return_value = payload
    profile = MagicMock()
    profile.load_profile.return_value = None

    rag = RAGService(search_service=search, profile_service=profile)
    llm = _SequenceLLM(
        [_completion("Entrypoint `start` works [src/app.py:L1-L2].", CompletionStatus.COMPLETED)]
    )
    rag.llm_service = llm

    result = rag.ask("acme/repo", "Explain src/app.py", repository_id="acme/repo")
    assert result["context_used"] == 1
    assert llm.calls[0][1] == 900


def test_concurrent_safe_generate_completion_calls_remain_bounded():
    from concurrent.futures import ThreadPoolExecutor

    def run_once(idx: int):
        llm = _SequenceLLM(
            [
                _completion(f"Part {idx}", CompletionStatus.OUTPUT_LIMIT, reason="length"),
                _completion(f"Part {idx} tail", CompletionStatus.OUTPUT_LIMIT, reason="length"),
            ]
        )
        return _safe_generate_completion(llm, f"Evidence {idx}", max_tokens=900), len(llm.calls)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(run_once, range(6)))

    for res, call_count in outcomes:
        assert call_count == 2
        assert res.retry_count == 1
        assert res.response_status == "incomplete"
