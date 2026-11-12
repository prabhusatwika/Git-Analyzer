from unittest.mock import MagicMock

from app.core.config import settings
from app.services.llm import llm_service
from app.services.llm.llm_service import LLMService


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
