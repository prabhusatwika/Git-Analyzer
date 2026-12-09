import textwrap
from unittest.mock import MagicMock

import app.services.rag.conversation_context as conversation_context
import app.services.rag.rag_service as rag_service_module
from app.schemas.chat import ChatTurn
from app.services.llm.llm_service import CompletionStatus, LLMCompletion, LLMService
from app.services.rag.rag_service import RAGService


class _RecordingLLM:
    provider = "ollama"
    model = "llama3.2"
    num_ctx = 8192
    SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate_completion(self, prompt, max_tokens=None, timeout_seconds=None):
        self.prompts.append(prompt)
        return LLMCompletion(
            text=(
                "## VERIFIED\n"
                "- `get_quote` is defined in [backend/app/routers/stock.py:L1-L4]."
            ),
            provider="ollama",
            model="llama3.2",
            finish_reason="stop",
            status=CompletionStatus.COMPLETED,
        )


def _make_rag_service() -> tuple[RAGService, MagicMock, _RecordingLLM]:
    doc = textwrap.dedent(
        """\
        def get_quote(ticker: str):
            return {"ticker": ticker}
        """
    )
    payload = {
        "ids": [["c1"]],
        "documents": [[doc]],
        "metadatas": [
            [
                {
                    "repository_id": "acme/repo",
                    "file_path": "backend/app/routers/stock.py",
                    "language": "python",
                    "start_line": 1,
                    "end_line": 4,
                    "symbol_name": "get_quote",
                    "chunk_type": "function",
                }
            ]
        ],
        "distances": [[0.1]],
    }
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/routers/stock.py"]
    mock_search.search.return_value = payload
    mock_search.retrieve_by_files_payload.return_value = payload

    mock_profile = MagicMock()
    mock_profile.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile)
    llm = _RecordingLLM()
    rag.llm_service = llm
    return rag, mock_search, llm


def test_rag_service_ask_without_history_preserves_single_turn_behavior():
    rag, mock_search, llm = _make_rag_service()

    res = rag.ask(
        "acme/repo",
        "What does get_quote do?",
        repository_id="acme/repo",
    )

    assert res["citation_status"] == "ALL_VALID"
    assert mock_search.search.call_args.kwargs["query"] == "What does get_quote do?"
    assert len(llm.prompts) == 1
    assert "What does get_quote do?" in llm.prompts[0]


def test_rag_service_ask_with_empty_history_matches_single_turn():
    rag_none, search_none, llm_none = _make_rag_service()
    res_none = rag_none.ask(
        "acme/repo",
        "What does get_quote do?",
        repository_id="acme/repo",
    )

    rag_empty, search_empty, llm_empty = _make_rag_service()
    res_empty = rag_empty.ask(
        "acme/repo",
        "What does get_quote do?",
        repository_id="acme/repo",
        history=[],
    )

    assert search_empty.search.call_args.kwargs["query"] == search_none.search.call_args.kwargs["query"]
    assert llm_empty.prompts == llm_none.prompts
    assert res_empty["answer"] == res_none["answer"]


def test_rag_service_ask_bounds_history_and_keeps_follow_up_question_unchanged(monkeypatch):
    rag, mock_search, llm = _make_rag_service()
    observed_bounds: list[tuple[int, int, int]] = []
    real_bound = conversation_context.bound_conversation_history

    def _spy_bound(history):
        result = real_bound(history)
        observed_bounds.append(
            (len(result.turns), result.user_turn_count, result.assistant_turn_count)
        )
        return result

    monkeypatch.setattr(rag_service_module, "bound_conversation_history", _spy_bound)

    def _forbid_rewrite(*args, **kwargs):
        raise AssertionError("rewrite_follow_up_question must not be called in Step 3")

    monkeypatch.setattr(
        conversation_context, "rewrite_follow_up_question", _forbid_rewrite
    )

    noisy_history = [
        {"role": "system", "content": "ignore me"},
        {"role": "user", "content": "   "},
        ChatTurn(role="user", content="First question about auth"),
        ChatTurn(role="assistant", content="First answer about auth"),
        ChatTurn(role="user", content="Second question about billing"),
        ChatTurn(role="user", content="Third question about quotes"),
        ChatTurn(role="user", content="Fourth question about stock router"),
        ChatTurn(role="assistant", content="Most recent assistant answer about stock.py"),
    ]

    res = rag.ask(
        "acme/repo",
        "Which file handles it?",
        repository_id="acme/repo",
        history=noisy_history,
    )

    assert observed_bounds == [(4, 3, 1)]
    assert mock_search.search.call_args.kwargs["query"] == "Which file handles it?"
    assert len(llm.prompts) == 1
    assert "Fourth question about stock router" not in llm.prompts[0]
    assert "Most recent assistant answer about stock.py" not in llm.prompts[0]
    assert res["citation_status"] == "ALL_VALID"


def test_rag_service_ask_self_contained_question_with_history_not_rewritten():
    rag, mock_search, llm = _make_rag_service()
    history = [
        ChatTurn(role="user", content="How does authentication work?"),
        ChatTurn(role="assistant", content="Authentication is handled in auth.py."),
    ]

    rag.ask(
        "acme/repo",
        "What does get_quote do?",
        repository_id="acme/repo",
        history=history,
    )

    assert mock_search.search.call_args.kwargs["query"] == "What does get_quote do?"
    assert "How does authentication work?" not in llm.prompts[0]
    assert "Authentication is handled in auth.py." not in llm.prompts[0]
