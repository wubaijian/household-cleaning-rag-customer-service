from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    app_name: str = "E-commerce Policy RAG"
    database_url: str = "postgresql+asyncpg://postgres:admin@localhost:5432/knowledge_base"

    embedding_provider: str = "aihubmix"
    openai_base_url: str = "https://aihubmix.com/v1"
    openai_api_key: str = ""
    llm_model: str = "qwen-plus-latest"
    embedding_model: str = "text-embedding-v4"
    embedding_dimension: int = 1024
    embedding_batch_size: int = 10

    chunk_size: int = 500
    chunk_overlap: int = 80
    retrieval_candidate_k: int = 10
    retrieval_top_k: int = 5
    max_cosine_distance: float = 0.5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> RagSettings:
    return RagSettings()
