import math

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "RepoMind AI API"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    ENABLE_DOCS: bool = True

    HOST: str = "0.0.0.0"
    PORT: int = 8000

    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/repomind"
    REDIS_URL: str = "redis://localhost:6379/0"
    INTERNAL_API_SECRET: str = ""

    # Ollama / LLM configuration
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_TEMPERATURE: float = 0.1
    OLLAMA_TOP_P: float = 0.9

    # RAG context packing & budget settings (conservative defaults for local llama3.2)
    RAG_MAX_CONTEXT_CHARS: int = 10000
    RAG_MAX_MERGED_CHUNK_CHARS: int = 3600
    RAG_RESPONSE_TOKEN_RESERVE: int = 1536
    RAG_CHARS_PER_TOKEN_ESTIMATE: float = 2.5
    RAG_PROFILE_SUMMARY_MAX_CHARS: int = 1200

    # Repository indexing safety limits
    INDEX_MAX_FILES: int = 1000
    INDEX_MAX_FILE_SIZE_BYTES: int = 1_048_576
    INDEX_MAX_TOTAL_BYTES: int = 25 * 1024 * 1024

    # Intelligent code chunking settings
    CHUNK_MAX_CHARS: int = 1200
    CHUNK_MIN_CHARS: int = 100
    CHUNK_OVERLAP_CHARS: int = 250

    # Repository profile storage
    PROFILE_STORAGE_DIR: str = "storage/profiles"

    # Batch embedding and vector upsert settings
    EMBEDDING_BATCH_SIZE: int = 64
    VECTOR_UPSERT_BATCH_SIZE: int = 256
    BGE_QUERY_PREFIX_ENABLED: bool = True
    BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "

    # Hybrid search (BM25 + dense vector) settings
    BM25_STORAGE_DIR: str = "storage/bm25"
    BM25_TOP_K: int = 20
    DENSE_TOP_K: int = 20
    HYBRID_TOP_K: int = 12
    HYBRID_MAX_CHUNKS_PER_FILE: int = 2
    BM25_WEIGHT: float = 0.4
    DENSE_WEIGHT: float = 0.6
    RRF_K: int = 60
    HYBRID_FUSION_METHOD: str = "rrf"
    BM25_QUERY_EXPANSION_ENABLED: bool = False

    # Local cross-encoder reranking settings (opt-in until benchmark-validated)
    RERANKER_ENABLED: bool = False
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_CANDIDATE_COUNT: int = 20
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_MAX_LENGTH: int = 512
    RERANKER_DEVICE: str = "cpu"

    @field_validator("EMBEDDING_BATCH_SIZE", "VECTOR_UPSERT_BATCH_SIZE")
    @classmethod
    def validate_positive_batch_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Batch size must be at least 1.")
        return value

    @field_validator("BM25_TOP_K", "DENSE_TOP_K", "HYBRID_TOP_K")
    @classmethod
    def validate_positive_top_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Search top-k value must be at least 1.")
        return value

    @field_validator("HYBRID_MAX_CHUNKS_PER_FILE", mode="before")
    @classmethod
    def reject_bool_for_max_chunks_per_file(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("HYBRID_MAX_CHUNKS_PER_FILE cannot be a boolean.")
        return value

    @field_validator("HYBRID_MAX_CHUNKS_PER_FILE")
    @classmethod
    def validate_max_chunks_per_file(cls, value: int) -> int:
        if value < 1:
            raise ValueError(
                f"HYBRID_MAX_CHUNKS_PER_FILE must be at least 1, got {value!r}."
            )
        return int(value)

    @field_validator("RRF_K")
    @classmethod
    def validate_rrf_k(cls, value: int) -> int:
        if isinstance(value, bool) or value < 1:
            raise ValueError("RRF_K must be at least 1.")
        return int(value)

    @field_validator("HYBRID_FUSION_METHOD")
    @classmethod
    def validate_hybrid_fusion_method(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"rrf", "weighted"}:
            raise ValueError(
                "HYBRID_FUSION_METHOD must be 'rrf' or 'weighted', "
                f"got {value!r}."
            )
        return normalized

    @field_validator("BM25_WEIGHT", "DENSE_WEIGHT")
    @classmethod
    def validate_non_negative_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Search weight must be a finite non-negative number.")
        return float(value)

    @field_validator(
        "RAG_MAX_CONTEXT_CHARS",
        "RAG_MAX_MERGED_CHUNK_CHARS",
        "RAG_RESPONSE_TOKEN_RESERVE",
        "RAG_PROFILE_SUMMARY_MAX_CHARS",
        mode="before",
    )
    @classmethod
    def reject_bool_for_rag_budget_ints(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("RAG context budget setting cannot be a boolean.")
        return value

    @field_validator("RAG_MAX_CONTEXT_CHARS")
    @classmethod
    def validate_rag_max_context_chars(cls, value: int) -> int:
        if value < 200 or value > 200000:
            raise ValueError(
                f"RAG_MAX_CONTEXT_CHARS must be between 200 and 200000, got {value!r}."
            )
        return int(value)

    @field_validator("RAG_MAX_MERGED_CHUNK_CHARS")
    @classmethod
    def validate_rag_max_merged_chunk_chars(cls, value: int) -> int:
        if value < 100 or value > 100000:
            raise ValueError(
                f"RAG_MAX_MERGED_CHUNK_CHARS must be between 100 and 100000, got {value!r}."
            )
        return int(value)

    @field_validator("RAG_RESPONSE_TOKEN_RESERVE")
    @classmethod
    def validate_rag_response_token_reserve(cls, value: int) -> int:
        if value < 128 or value > 32768:
            raise ValueError(
                f"RAG_RESPONSE_TOKEN_RESERVE must be between 128 and 32768, got {value!r}."
            )
        return int(value)

    @field_validator("RAG_PROFILE_SUMMARY_MAX_CHARS")
    @classmethod
    def validate_rag_profile_summary_max_chars(cls, value: int) -> int:
        if value < 200 or value > 10000:
            raise ValueError(
                "RAG_PROFILE_SUMMARY_MAX_CHARS must be between 200 and 10000, "
                f"got {value!r}."
            )
        return int(value)

    @field_validator("RAG_CHARS_PER_TOKEN_ESTIMATE", mode="before")
    @classmethod
    def reject_bool_for_rag_chars_per_token(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("RAG_CHARS_PER_TOKEN_ESTIMATE cannot be a boolean.")
        return value

    @field_validator("RAG_CHARS_PER_TOKEN_ESTIMATE")
    @classmethod
    def validate_rag_chars_per_token(cls, value: float) -> float:
        if not math.isfinite(value) or value < 1.0 or value > 6.0:
            raise ValueError(
                "RAG_CHARS_PER_TOKEN_ESTIMATE must be a finite number between 1.0 and 6.0, "
                f"got {value!r}."
            )
        return float(value)

    @field_validator("BGE_QUERY_PREFIX")
    @classmethod
    def validate_bge_query_prefix(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("BGE_QUERY_PREFIX cannot be empty.")
        # Preserve exact trailing whitespace required by BGE instruction format.
        return value

    @field_validator("RERANKER_MODEL")
    @classmethod
    def validate_reranker_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("RERANKER_MODEL cannot be empty.")
        return cleaned

    @field_validator(
        "RERANKER_CANDIDATE_COUNT",
        "RERANKER_BATCH_SIZE",
        "RERANKER_MAX_LENGTH",
        mode="before",
    )
    @classmethod
    def reject_bool_for_reranker_ints(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Reranker integer setting cannot be a boolean.")
        return value

    @field_validator("RERANKER_CANDIDATE_COUNT")
    @classmethod
    def validate_reranker_candidate_count(cls, value: int) -> int:
        if value < 1 or value > 500:
            raise ValueError(
                f"RERANKER_CANDIDATE_COUNT must be between 1 and 500, got {value!r}."
            )
        return int(value)

    @field_validator("RERANKER_BATCH_SIZE")
    @classmethod
    def validate_reranker_batch_size(cls, value: int) -> int:
        if value < 1 or value > 256:
            raise ValueError(
                f"RERANKER_BATCH_SIZE must be between 1 and 256, got {value!r}."
            )
        return int(value)

    @field_validator("RERANKER_MAX_LENGTH")
    @classmethod
    def validate_reranker_max_length(cls, value: int) -> int:
        if value < 64 or value > 8192:
            raise ValueError(
                f"RERANKER_MAX_LENGTH must be between 64 and 8192, got {value!r}."
            )
        return int(value)

    @field_validator("RERANKER_DEVICE")
    @classmethod
    def validate_reranker_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {"cpu", "cuda", "mps", "auto"}:
            return normalized
        if normalized.startswith("cuda:") and normalized[5:].isdigit():
            return normalized
        raise ValueError(
            "RERANKER_DEVICE must be 'cpu', 'cuda', 'cuda:<index>', 'mps', or 'auto', "
            f"got {value!r}."
        )

    @model_validator(mode="after")
    def validate_hybrid_weights_sum(self) -> "Settings":
        if (self.BM25_WEIGHT + self.DENSE_WEIGHT) <= 0.0:
            raise ValueError("BM25_WEIGHT and DENSE_WEIGHT cannot both be zero.")
        return self


settings = Settings()
