"""Settings, read from RAG_* environment variables or a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", env_file=PROJECT_DIR / ".env", extra="ignore"
    )

    ollama_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen2.5:1.5b"
    embed_model: str = "all-minilm"
    request_timeout_s: float = 300
    top_k: int = 4
    # Relevance gate on the hybrid score (0 to 1, see app/retrieval.py). With all-minilm and the
    # seed data, unrelated questions reached at most 0.22 and loosely worded matches started at 0.26.
    # Rather low than high: the model can still say that the evidence does not answer a question,
    # but nothing can bring back a policy that was dropped here and contradicts another one.
    min_score: float = 0.24
    seed_dir: Path = PROJECT_DIR / "data" / "seed"
