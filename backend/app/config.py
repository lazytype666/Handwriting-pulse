from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str
    jwt_secret: str
    jwt_access_ttl_sec: int
    jwt_refresh_ttl_sec: int
    require_auth: bool
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    vlm_base_url: str
    vlm_api_key: str
    vlm_model: str
    llm_rate_limit_per_min: int
    general_rate_limit_per_min: int
    dataset_storage_dir: Path


def load_settings() -> Settings:
    base_dir = Path(__file__).resolve().parent.parent
    default_db = f"sqlite:///{(base_dir / 'inkpulse_backend.db').as_posix()}"
    llm_base = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    llm_key = os.getenv("LLM_API_KEY", "").strip()
    llm_model = os.getenv("LLM_MODEL", "").strip()
    vlm_base = os.getenv("VLM_BASE_URL", "").strip().rstrip("/") or llm_base
    vlm_key = os.getenv("VLM_API_KEY", "").strip() or llm_key
    vlm_model = os.getenv("VLM_MODEL", "").strip() or llm_model

    storage_raw = os.getenv("DATASET_STORAGE_DIR", "").strip()
    storage_dir = Path(storage_raw) if storage_raw else (base_dir / "storage" / "contributions")

    return Settings(
        database_url=os.getenv("DATABASE_URL", "").strip() or default_db,
        redis_url=os.getenv("REDIS_URL", "").strip(),
        jwt_secret=os.getenv("JWT_SECRET", "dev-change-this-secret-in-production-min-32-bytes").strip(),
        jwt_access_ttl_sec=_env_int("JWT_ACCESS_TTL_SEC", 3600),
        jwt_refresh_ttl_sec=_env_int("JWT_REFRESH_TTL_SEC", 2592000),
        require_auth=_env_bool("REQUIRE_AUTH", True),
        llm_base_url=llm_base,
        llm_api_key=llm_key,
        llm_model=llm_model,
        vlm_base_url=vlm_base,
        vlm_api_key=vlm_key,
        vlm_model=vlm_model,
        llm_rate_limit_per_min=_env_int("LLM_RATE_LIMIT_PER_MIN", 30),
        general_rate_limit_per_min=_env_int("GENERAL_RATE_LIMIT_PER_MIN", 120),
        dataset_storage_dir=storage_dir,
    )


settings = load_settings()
