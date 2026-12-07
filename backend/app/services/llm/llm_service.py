from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ollama import Client, chat

from app.core.config import settings
from app.services.rag.prompt_service import PromptService

logger = logging.getLogger(__name__)
_DEFAULT_OLLAMA_CHAT = chat
_OLLAMA_GENERATION_LOCK = threading.Lock()


def get_available_ram_mb() -> float | None:
    """Return available physical system RAM in MiB, or None if unavailable."""
    try:
        if sys.platform == "win32":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullAvailPhys / (1024 * 1024), 1)
        elif sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 1)
    except Exception:
        return None
    return None


class CompletionStatus(StrEnum):
    COMPLETED = "completed"
    OUTPUT_LIMIT = "output_limit"
    EMPTY = "empty"
    UNKNOWN = "unknown"
    PROVIDER_ERROR = "provider_error"


@dataclass(frozen=True)
class LLMCompletion:
    text: str
    provider: str
    model: str | None
    finish_reason: str | None
    status: CompletionStatus
    token_usage: dict[str, int] = field(default_factory=dict)
    error: Exception | None = None
    recovery_attempted: bool = False
    retry_count: int = 0
    queue_wait_seconds: float = 0.0

    @property
    def reached_output_limit(self) -> bool:
        return self.status == CompletionStatus.OUTPUT_LIMIT


class LLMService:
    SYSTEM_PROMPT = PromptService.SYSTEM_PROMPT

    def __init__(
        self,
        model: str | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        provider: str | None = None,
        timeout_seconds: float | None = None,
    ):
        raw_provider = provider or getattr(settings, "LLM_PROVIDER", "ollama") or "ollama"
        self.provider = raw_provider.strip().lower()
        self.model = settings.OLLAMA_MODEL if model is None else model
        self.num_ctx = settings.OLLAMA_NUM_CTX if num_ctx is None else num_ctx
        self.temperature = settings.OLLAMA_TEMPERATURE if temperature is None else temperature
        self.top_p = settings.OLLAMA_TOP_P if top_p is None else top_p
        raw_timeout = (
            getattr(settings, "OLLAMA_TIMEOUT_SECONDS", 120.0)
            if timeout_seconds is None
            else timeout_seconds
        )
        self.timeout_seconds = max(1.0, float(raw_timeout))
        self.gemini_api_key = getattr(settings, "GEMINI_API_KEY", "") or ""
        self.gemini_model = (
            getattr(settings, "GEMINI_MODEL", "gemini-1.5-flash") or "gemini-1.5-flash"
        )

    @staticmethod
    def _as_mapping(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            return dumped if isinstance(dumped, dict) else {}
        legacy_dict = getattr(value, "dict", None)
        if callable(legacy_dict):
            dumped = legacy_dict()
            return dumped if isinstance(dumped, dict) else {}
        return {}

    @staticmethod
    def _usage(values: dict[str, Any], keys: dict[str, str]) -> dict[str, int]:
        usage: dict[str, int] = {}
        for source, target in keys.items():
            value = values.get(source)
            if isinstance(value, int) and not isinstance(value, bool):
                usage[target] = value
        return usage

    @staticmethod
    def _classify_completion(
        *,
        text: str,
        finish_reason: str | None,
        output_tokens: int | None,
        max_tokens: int | None,
        limit_reasons: set[str],
        completed_reasons: set[str],
    ) -> CompletionStatus:
        if not text.strip():
            return CompletionStatus.EMPTY
        normalized_reason = finish_reason.strip().upper() if finish_reason else None
        if normalized_reason in limit_reasons:
            return CompletionStatus.OUTPUT_LIMIT
        if max_tokens and output_tokens is not None and output_tokens >= max_tokens:
            return CompletionStatus.OUTPUT_LIMIT
        if normalized_reason in completed_reasons:
            return CompletionStatus.COMPLETED
        return CompletionStatus.UNKNOWN

    def _parse_ollama_response(
        self, response: dict[str, Any], max_tokens: int | None = None
    ) -> LLMCompletion:
        response = self._as_mapping(response)
        message = self._as_mapping(response.get("message"))
        text = str(message.get("content") or "")
        finish_reason = response.get("done_reason")
        finish_reason = str(finish_reason) if finish_reason is not None else None
        usage = self._usage(
            response,
            {"prompt_eval_count": "input_tokens", "eval_count": "output_tokens"},
        )
        status = self._classify_completion(
            text=text,
            finish_reason=finish_reason,
            output_tokens=usage.get("output_tokens"),
            max_tokens=max_tokens,
            limit_reasons={"LENGTH", "MAX_TOKENS", "MAX_OUTPUT_TOKENS"},
            completed_reasons={"STOP"},
        )
        return LLMCompletion(
            text=text,
            provider="ollama",
            model=str(response.get("model") or self.model),
            finish_reason=finish_reason,
            status=status,
            token_usage=usage,
        )

    def _parse_gemini_response(
        self, data: dict[str, Any], max_tokens: int | None = None
    ) -> LLMCompletion:
        data = self._as_mapping(data)
        candidates = data.get("candidates") or []
        candidate = self._as_mapping(candidates[0]) if candidates else {}
        content = self._as_mapping(candidate.get("content"))
        parts = content.get("parts") or []
        text = "".join(str(part.get("text") or "") for part in parts)
        finish_reason = candidate.get("finishReason")
        finish_reason = str(finish_reason) if finish_reason is not None else None
        usage_metadata = self._as_mapping(data.get("usageMetadata"))
        usage = self._usage(
            usage_metadata,
            {
                "promptTokenCount": "input_tokens",
                "candidatesTokenCount": "output_tokens",
                "totalTokenCount": "total_tokens",
            },
        )
        status = self._classify_completion(
            text=text,
            finish_reason=finish_reason,
            output_tokens=usage.get("output_tokens"),
            max_tokens=max_tokens,
            limit_reasons={"MAX_TOKENS", "MAX_OUTPUT_TOKENS"},
            completed_reasons={"STOP"},
        )
        return LLMCompletion(
            text=text,
            provider="gemini",
            model=str(data.get("modelVersion") or self.gemini_model),
            finish_reason=finish_reason,
            status=status,
            token_usage=usage,
        )

    def _generate_gemini_completion(
        self, prompt: str, max_tokens: int | None = None
    ) -> LLMCompletion:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured in settings.")
        import httpx

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.gemini_api_key,
            "Content-Type": "application/json",
        }
        generation_config: dict[str, Any] = {
            "temperature": self.temperature,
            "topP": self.top_p,
        }
        if max_tokens is not None and max_tokens > 0:
            generation_config["maxOutputTokens"] = max_tokens

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "systemInstruction": {"parts": [{"text": self.SYSTEM_PROMPT}]},
            "generationConfig": generation_config,
        }
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                return self._parse_gemini_response(resp.json(), max_tokens=max_tokens)
        except httpx.HTTPStatusError as exc:
            logger.error("Gemini API HTTP error %d", exc.response.status_code)
            raise RuntimeError(f"Gemini API returned HTTP {exc.response.status_code}") from None
        except httpx.HTTPError:
            logger.error("Gemini API network connection error")
            raise RuntimeError("Gemini API request failed: network or connection error") from None

    def _generate_ollama_completion(
        self,
        prompt: str,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMCompletion:
        options: dict[str, Any] = {
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if max_tokens is not None and max_tokens > 0:
            options["num_predict"] = max_tokens

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        effective_timeout = (
            self.timeout_seconds if timeout_seconds is None else max(1.0, float(timeout_seconds))
        )
        deadline = time.monotonic() + effective_timeout
        queue_started = time.monotonic()
        acquired = _OLLAMA_GENERATION_LOCK.acquire(timeout=effective_timeout)
        queue_wait = round(time.monotonic() - queue_started, 3)
        if not acquired:
            raise TimeoutError(
                f"Ollama generation queue wait timed out after {effective_timeout:.1f}s"
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            _OLLAMA_GENERATION_LOCK.release()
            raise TimeoutError(
                f"Ollama generation deadline expired while queued ({effective_timeout:.1f}s)"
            )

        if chat is _DEFAULT_OLLAMA_CHAT:
            client = Client(timeout=max(1.0, remaining))
            done_event = threading.Event()
            worker_state: dict[str, Any] = {}

            def _run_chat() -> None:
                try:
                    worker_state["response"] = client.chat(
                        model=self.model,
                        messages=messages,
                        options=options,
                    )
                except Exception as exc:
                    worker_state["error"] = exc
                finally:
                    try:
                        _OLLAMA_GENERATION_LOCK.release()
                    except RuntimeError:
                        pass
                    done_event.set()

            worker = threading.Thread(
                target=_run_chat,
                name="ollama-single-flight",
                daemon=True,
            )
            worker.start()
            finished = done_event.wait(timeout=max(0.05, remaining))
            if not finished:
                # Close underlying httpx client to abort the socket and signal Ollama cancellation.
                http_client = getattr(client, "_client", None)
                if http_client is not None:
                    try:
                        http_client.close()
                    except Exception:
                        pass
                done_event.wait(timeout=1.0)
                raise TimeoutError(
                    f"Ollama generation timed out after {effective_timeout:.1f}s deadline"
                )
            if "error" in worker_state:
                raise worker_state["error"]
            response = worker_state.get("response")
        else:
            try:
                response = chat(
                    model=self.model,
                    messages=messages,
                    options=options,
                )
            finally:
                _OLLAMA_GENERATION_LOCK.release()

        parsed = self._parse_ollama_response(response, max_tokens=max_tokens)
        if queue_wait > 0:
            return LLMCompletion(
                text=parsed.text,
                provider=parsed.provider,
                model=parsed.model,
                finish_reason=parsed.finish_reason,
                status=parsed.status,
                token_usage=parsed.token_usage,
                error=parsed.error,
                recovery_attempted=parsed.recovery_attempted,
                retry_count=parsed.retry_count,
                queue_wait_seconds=queue_wait,
            )
        return parsed

    def generate_completion(
        self,
        prompt: str,
        max_tokens: int | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> LLMCompletion:
        started_at = time.monotonic()
        try:
            if self.provider == "gemini":
                completion = self._generate_gemini_completion(prompt, max_tokens=max_tokens)
            else:
                completion = self._generate_ollama_completion(
                    prompt,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                )
            elapsed = time.monotonic() - started_at
            logger.info(
                "LLM inference provider=%s model=%s status=%s duration_s=%.3f "
                "queue_wait_s=%.3f input_tokens=%s output_tokens=%s",
                completion.provider,
                completion.model,
                completion.status.value,
                elapsed,
                completion.queue_wait_seconds,
                completion.token_usage.get("input_tokens"),
                completion.token_usage.get("output_tokens"),
            )
            return completion
        except Exception as exc:
            elapsed = time.monotonic() - started_at
            is_timeout = (
                isinstance(exc, TimeoutError)
                or "timeout" in type(exc).__name__.lower()
                or "timed out" in str(exc).lower()
            )
            logger.warning(
                "LLM inference failed provider=%s model=%s timeout=%s duration_s=%.3f error=%s",
                self.provider,
                self.gemini_model if self.provider == "gemini" else self.model,
                is_timeout,
                elapsed,
                type(exc).__name__,
            )
            return LLMCompletion(
                text="",
                provider=self.provider,
                model=self.gemini_model if self.provider == "gemini" else self.model,
                finish_reason="timeout" if is_timeout else "provider_error",
                status=CompletionStatus.PROVIDER_ERROR,
                error=exc,
            )

    # String-returning provider methods remain available for existing integrations.
    def _generate_gemini(self, prompt: str, max_tokens: int | None = None) -> str:
        return self._generate_gemini_completion(prompt, max_tokens=max_tokens).text

    def _generate_ollama(self, prompt: str, max_tokens: int | None = None) -> str:
        return self._generate_ollama_completion(prompt, max_tokens=max_tokens).text

    def generate_answer(self, prompt: str, max_tokens: int | None = None) -> str:
        completion = self.generate_completion(prompt, max_tokens=max_tokens)
        if completion.status == CompletionStatus.PROVIDER_ERROR:
            raise completion.error or RuntimeError("LLM provider request failed.")
        return completion.text
