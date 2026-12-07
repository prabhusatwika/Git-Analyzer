from unittest.mock import MagicMock

import httpx
import pytest

from app.core.config import settings
from app.services.llm import llm_service
from app.services.llm.llm_service import CompletionStatus, LLMService


def test_llm_service_uses_default_ollama_options(monkeypatch):
    mock_chat = MagicMock(return_value={"message": {"content": "Verified answer"}})
    monkeypatch.setattr(llm_service, "chat", mock_chat)

    service = LLMService()
    answer = service.generate_answer("Explain main.py")

    assert answer == "Verified answer"
    mock_chat.assert_called_once()
    kwargs = mock_chat.call_args.kwargs
    assert kwargs["model"] == "llama3.2"
    assert kwargs["options"] == {
        "num_ctx": 8192,
        "temperature": 0.1,
        "top_p": 0.9,
    }
    assert kwargs["messages"][0]["role"] == "system"
    assert kwargs["messages"][1] == {"role": "user", "content": "Explain main.py"}


def test_llm_service_respects_settings_and_custom_overrides(monkeypatch):
    mock_chat = MagicMock(return_value={"message": {"content": "Custom response"}})
    monkeypatch.setattr(llm_service, "chat", mock_chat)
    monkeypatch.setattr(settings, "OLLAMA_MODEL", "llama3.2:latest")
    monkeypatch.setattr(settings, "OLLAMA_NUM_CTX", 4096)
    monkeypatch.setattr(settings, "OLLAMA_TEMPERATURE", 0.2)
    monkeypatch.setattr(settings, "OLLAMA_TOP_P", 0.85)

    service = LLMService()
    assert service.generate_answer("Hi") == "Custom response"
    assert mock_chat.call_args.kwargs["model"] == "llama3.2:latest"
    assert mock_chat.call_args.kwargs["options"] == {
        "num_ctx": 4096,
        "temperature": 0.2,
        "top_p": 0.85,
    }

    custom = LLMService(model="llama3.2", num_ctx=16384, temperature=0.0, top_p=0.95)
    custom.generate_answer("Override")
    assert mock_chat.call_args.kwargs["options"] == {
        "num_ctx": 16384,
        "temperature": 0.0,
        "top_p": 0.95,
    }


@pytest.mark.parametrize("limit", [700, 0, None])
def test_ollama_request_payload_for_token_limit(monkeypatch, limit):
    mock_chat = MagicMock(return_value={"message": {"content": "ok"}})
    monkeypatch.setattr(llm_service, "chat", mock_chat)
    service = LLMService(model="llama3.2")

    service.generate_answer("Prompt", max_tokens=limit)

    assert mock_chat.call_args.kwargs == {
        "model": "llama3.2",
        "messages": [
            {"role": "system", "content": service.SYSTEM_PROMPT},
            {"role": "user", "content": "Prompt"},
        ],
        "options": {
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "temperature": settings.OLLAMA_TEMPERATURE,
            "top_p": settings.OLLAMA_TOP_P,
            **({"num_predict": limit} if limit and limit > 0 else {}),
        },
    }


@pytest.mark.parametrize("limit", [700, 0, None])
def test_gemini_request_payload_for_token_limit(monkeypatch, limit):
    response = MagicMock()
    response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}}]
    }
    client = MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    client.post.return_value = response
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client))
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-test")
    service = LLMService(provider="gemini")

    assert service.generate_answer("Prompt", max_tokens=limit) == "ok"

    kwargs = client.post.call_args.kwargs
    assert client.post.call_args.args[0].endswith("/gemini-test:generateContent")
    assert kwargs["headers"]["x-goog-api-key"] == "test-key"
    assert kwargs["json"]["generationConfig"] == {
        "temperature": service.temperature,
        "topP": service.top_p,
        **({"maxOutputTokens": limit} if limit and limit > 0 else {}),
    }


def test_gemini_provider_error_handling(monkeypatch):
    response = MagicMock()
    response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "bad request", request=MagicMock(), response=MagicMock(status_code=429)
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    client.post.return_value = response
    monkeypatch.setattr(httpx, "Client", MagicMock(return_value=client))
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")

    with pytest.raises(RuntimeError, match="HTTP 429"):
        LLMService(provider="gemini").generate_answer("Prompt")


def test_ollama_provider_error_is_not_silenced(monkeypatch):
    mock_chat = MagicMock(side_effect=RuntimeError("Ollama unavailable"))
    monkeypatch.setattr(llm_service, "chat", mock_chat)

    with pytest.raises(RuntimeError, match="Ollama unavailable"):
        LLMService(provider="ollama").generate_answer("Prompt")

    completion = LLMService(provider="ollama").generate_completion("Prompt")
    assert completion.status == CompletionStatus.PROVIDER_ERROR
    assert isinstance(completion.error, RuntimeError)


@pytest.mark.parametrize(
    ("response", "limit", "expected_status"),
    [
        (
            {
                "model": "llama3.2",
                "message": {"content": "done"},
                "done_reason": "stop",
                "eval_count": 8,
            },
            20,
            CompletionStatus.COMPLETED,
        ),
        (
            {
                "model": "llama3.2",
                "message": {"content": "partial"},
                "done_reason": "length",
                "eval_count": 20,
            },
            20,
            CompletionStatus.OUTPUT_LIMIT,
        ),
        (
            {"model": "llama3.2", "message": {"content": "maybe done"}},
            20,
            CompletionStatus.UNKNOWN,
        ),
        (
            {"model": "llama3.2", "message": {"content": ""}, "done_reason": "stop"},
            20,
            CompletionStatus.EMPTY,
        ),
    ],
)
def test_ollama_completion_metadata_classification(response, limit, expected_status):
    completion = LLMService(model="llama3.2")._parse_ollama_response(
        response, max_tokens=limit
    )

    assert completion.status == expected_status
    assert completion.provider == "ollama"
    assert completion.model == "llama3.2"
    if response.get("eval_count"):
        assert completion.token_usage["output_tokens"] == response["eval_count"]


@pytest.mark.parametrize(
    ("data", "limit", "expected_status"),
    [
        (
            {
                "candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8},
            },
            20,
            CompletionStatus.COMPLETED,
        ),
        (
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "partial"}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {"candidatesTokenCount": 20},
            },
            20,
            CompletionStatus.OUTPUT_LIMIT,
        ),
        (
            {"candidates": [{"content": {"parts": [{"text": "uncertain"}]}}]},
            20,
            CompletionStatus.UNKNOWN,
        ),
        (
            {"candidates": []},
            20,
            CompletionStatus.EMPTY,
        ),
    ],
)
def test_gemini_completion_metadata_classification(
    monkeypatch, data, limit, expected_status
):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-test")
    completion = LLMService(provider="gemini")._parse_gemini_response(
        data, max_tokens=limit
    )

    assert completion.status == expected_status
    assert completion.provider == "gemini"
    assert completion.model == "gemini-test"
    if data.get("usageMetadata", {}).get("promptTokenCount"):
        assert completion.token_usage["input_tokens"] == 12


def test_legacy_generate_answer_still_returns_text_with_unknown_metadata(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "chat",
        MagicMock(return_value={"message": {"content": "Legacy answer"}}),
    )

    service = LLMService()
    assert service.generate_answer("Prompt") == "Legacy answer"
    assert service.generate_completion("Prompt").status == CompletionStatus.UNKNOWN


def test_ollama_client_uses_configured_timeout_and_classifies_timeout(monkeypatch):
    created_timeouts = []

    class FakeClient:
        def __init__(self, *, timeout=None):
            created_timeouts.append(timeout)

        def chat(self, *, model, messages, options):
            raise httpx.ReadTimeout("Ollama timed out")

    monkeypatch.setattr(llm_service, "Client", FakeClient)
    monkeypatch.setattr(settings, "OLLAMA_TIMEOUT_SECONDS", 45.0)
    service = LLMService(provider="ollama")

    completion = service.generate_completion("Prompt", max_tokens=900)
    assert created_timeouts == [45.0]
    assert completion.status == CompletionStatus.PROVIDER_ERROR
    assert completion.finish_reason == "timeout"
    assert isinstance(completion.error, httpx.ReadTimeout)

    override = service.generate_completion("Prompt", max_tokens=900, timeout_seconds=12.5)
    assert created_timeouts == [45.0, 12.5]
    assert override.finish_reason == "timeout"
