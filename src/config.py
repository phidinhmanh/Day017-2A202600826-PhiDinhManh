from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from model_provider import ProviderConfig, normalize_provider


@dataclass
class LabConfig:
    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def _env(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def _build_provider(prefix: str, fallback: ProviderConfig) -> ProviderConfig:
    provider = _env(f"{prefix}_PROVIDER") or _env("LLM_PROVIDER") or fallback.provider
    model_name = _env(f"{prefix}_MODEL") or _env("LLM_MODEL") or fallback.model_name
    temperature = float(_env(f"{prefix}_TEMPERATURE") or _env("LLM_TEMPERATURE") or fallback.temperature)
    api_key = _env(f"{prefix}_API_KEY") or fallback.api_key
    base_url = _env(f"{prefix}_BASE_URL") or _env("CUSTOM_BASE_URL") or fallback.base_url
    return ProviderConfig(
        provider=normalize_provider(provider),
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Load lab config from env + sensible defaults."""
    load_dotenv()
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    data_dir = root / "data"
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    base_provider = ProviderConfig(
        provider="custom",
        model_name="gemini/gemma-4-31b-it",
        temperature=0.0,
        api_key=_env("OPENAI_API_KEY"),
        base_url="http://localhost:20128/v1",
    )
    model = _build_provider("LLM", base_provider)
    judge_model = _build_provider("JUDGE", model)

    return LabConfig(
        base_dir=root,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=int(_env("COMPACT_THRESHOLD_TOKENS") or 1500),
        compact_keep_messages=int(_env("COMPACT_KEEP_MESSAGES") or 6),
        model=model,
        judge_model=judge_model,
    )
