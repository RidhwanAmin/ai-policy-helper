from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"  # text-embedding-3-small | local-384
    llm_provider: str = "stub"                        # openai | stub
    llm_model: str = "gpt-4o-mini"
    qdrant_url: str = "http://qdrant:6333"
    vector_store: str = "qdrant"                      # qdrant | memory
    collection_name: str = "policy_helper"
    chunk_size: int = 512
    chunk_overlap: int = 64
    score_threshold: float = 0.20   # lowered from 0.30; contextual embedding raises quality
    data_dir: str = "/app/data"


settings = Settings()
