"""Call an LLM through OpenAI-compatible APIs, with fallback between providers.

Free tiers have small quotas. `call_llm` tries the providers in order and moves
on when a provider fails on its side (quota, outage, network). Errors caused by
our own request (e.g. 400 Bad Request) are raised at once: retrying them
elsewhere would only hide a bug.
"""

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import openai
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# The SDK retries 429/5xx by itself, with a growing wait. Keep it short:
# switching provider is faster than waiting for a quota to come back.
SDK_MAX_RETRIES = 1
REQUEST_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint and the model to use there."""

    name: str  # e.g. "gemini"
    base_url: str
    api_key_env: str  # name of the environment variable holding the key
    model: str


@dataclass(frozen=True)
class LLMResponse:
    """The answer, plus what we need to track cost, latency and reproducibility."""

    text: str
    provider: str  # who actually answered
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float


class AllProvidersFailedError(RuntimeError):
    """Raised when no provider could answer."""


def default_providers() -> list[Provider]:
    """Fallback order: Gemini, then Groq, then OpenRouter.

    Model ids come from the environment (see .env.example) because free-tier
    models change often. A provider without a model id is skipped.
    """
    load_dotenv()  # read .env; variables already set in the environment win
    return [
        Provider(
            name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key_env="GEMINI_API_KEY",
            model=os.getenv("GEMINI_MODEL", ""),
        ),
        Provider(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        ),
        Provider(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            model=os.getenv("OPENROUTER_MODEL", ""),
        ),
    ]


def make_client(provider: Provider, api_key: str) -> openai.OpenAI:
    """Create the real OpenAI-compatible client for one provider."""
    return openai.OpenAI(
        base_url=provider.base_url,
        api_key=api_key,
        max_retries=SDK_MAX_RETRIES,
        timeout=REQUEST_TIMEOUT_S,
    )


def is_provider_error(error: Exception) -> bool:
    """True if the provider failed on its side, so trying the next one makes sense."""
    if isinstance(error, openai.APIConnectionError):  # includes timeouts
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def call_llm(
    system: str,
    user: str,
    providers: list[Provider] | None = None,
    client_factory: Callable[[Provider, str], openai.OpenAI] = make_client,
    max_tokens: int = 2048,
) -> LLMResponse:
    """Send one system + user message, trying each provider in order.

    Args:
        system: Role and rules for the model.
        user: The actual request (question, retrieved texts...).
        providers: Fallback order. None means `default_providers()`. Pass a
            single provider to pin the model (e.g. for evaluation).
        client_factory: Builds the client; tests pass a fake one.
        max_tokens: Maximum length of the answer.

    Returns:
        The first successful answer, with the provider that gave it.

    Raises:
        AllProvidersFailedError: If every provider was skipped or failed.
        openai.APIStatusError: For errors caused by our request (e.g. 400).
    """
    if providers is None:
        providers = default_providers()

    failures: list[str] = []
    for provider in providers:
        api_key = os.getenv(provider.api_key_env)
        if not api_key or not provider.model:
            logger.info("Skipping %s: missing API key or model id", provider.name)
            failures.append(f"{provider.name}: not configured")
            continue

        client = client_factory(provider, api_key)
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=provider.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
            )
        except openai.OpenAIError as error:
            if not is_provider_error(error):
                raise  # our bug: do not hide it behind another provider
            logger.warning(
                "%s failed (%s), trying the next provider", provider.name, error
            )
            failures.append(f"{provider.name}: {type(error).__name__}")
            continue
        latency_s = time.perf_counter() - start

        usage = response.usage  # may be None with some providers
        return LLMResponse(
            text=response.choices[0].message.content or "",
            provider=provider.name,
            model=provider.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            latency_s=latency_s,
        )

    raise AllProvidersFailedError(
        "No LLM provider could answer. " + "; ".join(failures)
    )
