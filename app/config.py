"""Application settings, loaded from environment variables / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    openai_fallback_model: str = "gpt-4o-mini"
    openai_reasoning_effort: str = "none"
    openai_timeout_seconds: float = 30.0

    # Discovery sources
    serper_api_key: str = ""
    youtube_api_key: str = ""

    # Server
    port: int = 4000
    log_level: str = "INFO"
    rate_limit_per_minute: int = 10
    # Number of reverse proxies in front of the app that APPEND to X-Forwarded-For (Render/Railway: 1).
    # 0 = ignore X-Forwarded-For and use the TCP peer address (safe default; header is spoofable).
    trusted_proxy_hops: int = 0

    # Discovery behaviour
    max_prospects: int = 25
    results_per_query: int = 10
    platform_timeout_seconds: float = 15.0
    request_timeout_seconds: float = 90.0
    cache_ttl_seconds: int = 3600
    enable_website_contact_crawl: bool = True
    max_websites_to_crawl: int = 10
    website_fetch_timeout_seconds: float = 6.0
    relevance_min_score: int = 50
    relevance_batch_size: int = 40


@lru_cache
def get_settings() -> Settings:
    return Settings()
