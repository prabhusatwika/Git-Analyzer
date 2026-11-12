from ollama import chat

from app.core.config import settings


class LLMService:
    SYSTEM_PROMPT = (
        "You are an expert software engineer. "
        "Answer questions only using the repository context provided. "
        "If the answer is not present in the context, clearly say so."
    )

    def __init__(
        self,
        model: str | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ):
        self.model = settings.OLLAMA_MODEL if model is None else model
        self.num_ctx = settings.OLLAMA_NUM_CTX if num_ctx is None else num_ctx
        self.temperature = (
            settings.OLLAMA_TEMPERATURE if temperature is None else temperature
        )
        self.top_p = settings.OLLAMA_TOP_P if top_p is None else top_p

    def generate_answer(self, prompt: str) -> str:
        response = chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            options={
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        )

        return response["message"]["content"]
