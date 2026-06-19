from __future__ import annotations

from dataclasses import dataclass

_PROVIDER_ALIASES = {
    "anthorpic": "anthropic",
    "anthropics": "anthropic",
    "google": "gemini",
    "gemini-google": "gemini",
    "chatgpt": "openai",
    "openai-compatible": "custom",
    "openai_compatible": "custom",
}


@dataclass
class ProviderConfig:
    provider: str
    model_name: str
    temperature: float
    api_key: str | None = None
    base_url: str | None = None


def normalize_provider(value: str) -> str:
    """Lowercase + fix common typos/aliases."""
    v = (value or "").strip().lower()
    return _PROVIDER_ALIASES.get(v, v)


def build_chat_model(config: ProviderConfig):
    """Dispatch to provider SDK. Lazy import to avoid hard deps."""
    provider = normalize_provider(config.provider)

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    if provider == "custom":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key or "not-required",
            base_url=config.base_url,
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
            base_url=config.base_url or "https://openrouter.ai/api/v1",
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=config.model_name,
            temperature=config.temperature,
            google_api_key=config.api_key,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.model_name,
            temperature=config.temperature,
            base_url=config.base_url or "http://localhost:11434",
        )

    raise ValueError(f"Unsupported provider: {config.provider!r}")