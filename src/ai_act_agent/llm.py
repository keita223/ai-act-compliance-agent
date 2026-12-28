"""Call an LLM through OpenAI-compatible APIs, with fallback between providers.

Free tiers have small quotas. `call_llm` tries the providers in order and moves
on when a provider fails on its side (quota, outage, network). Errors caused by
our own request (e.g. 400 Bad Request) are raised at once: retrying them
elsewhere would only hide a bug.
"""

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import openai
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# The SDK retries 429/5xx by itself, with a growing wait. Keep it short:
# switching provider is faster than waiting for a quota to come back.
SDK_MAX_RETRIES = 1
REQUEST_TIMEOUT_S = 60.0

# Structured outputs: first try + one corrective retry.
MAX_ATTEMPTS = 2

T = TypeVar("T", bound=BaseModel)  # "any Pydantic model"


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
    finish_reason: str | None = None  # "length" means cut by max_tokens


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
        # 413: too large for THIS provider's limits (seen with Groq's free tier,
        # 8,000 tokens per minute); another provider may accept it.
        return error.status_code in (413, 429) or error.status_code >= 500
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
        choice = response.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=provider.name,
            model=provider.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            latency_s=latency_s,
            finish_reason=getattr(choice, "finish_reason", None),
        )

    raise AllProvidersFailedError(
        "No LLM provider could answer. " + "; ".join(failures)
    )


# --- Structured outputs -------------------------------------------------------
# Native JSON modes differ between providers, and with the fallback we do not
# always know who answers. So we ask for JSON in the prompt and validate it
# ourselves with Pydantic: the only guarantee common to every provider.


@dataclass(frozen=True)
class StructuredResponse(Generic[T]):
    """A validated object, plus every LLM call it took to get it."""

    value: T
    attempts: list[LLMResponse]  # len > 1 means a corrective retry was needed


class StructuredOutputError(RuntimeError):
    """Raised when every attempt returned invalid JSON."""


def extract_json(text: str) -> str:
    """Return the JSON object inside an LLM answer.

    Models often wrap JSON in ```json fences or add a sentence around it.
    We keep what lies between the first "{" and the last "}".

    Raises:
        ValueError: If the text contains no JSON object.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No JSON object found in the answer.")
    return text[start : end + 1]


def json_instructions(schema: type[BaseModel]) -> str:
    """Instructions added to the system prompt: the schema and the output rule."""
    return (
        # Small models sometimes return the schema itself: say it explicitly.
        "Return only one JSON object matching this JSON schema, "
        "with no other text before or after it. Fill in the values: "
        "do not repeat the schema itself.\n" + json.dumps(schema.model_json_schema())
    )


def call_llm_json(
    system: str,
    user: str,
    schema: type[T],
    providers: list[Provider] | None = None,
    client_factory: Callable[[Provider, str], openai.OpenAI] = make_client,
    max_attempts: int = MAX_ATTEMPTS,
    max_tokens: int = 2048,
) -> StructuredResponse[T]:
    """Ask for JSON matching `schema`, validate it, retry with the error if invalid.

    Args:
        system: Role and rules for the model (the JSON rules are appended).
        user: The request.
        schema: Pydantic model the answer must match.
        providers, client_factory, max_tokens: passed to `call_llm`.
        max_attempts: Total number of LLM calls allowed (first try included).

    Returns:
        The validated object and the list of LLM calls made.

    Raises:
        StructuredOutputError: If no attempt produced valid JSON.
        AllProvidersFailedError: If no provider could answer (from `call_llm`).
    """
    full_system = f"{system}\n\n{json_instructions(schema)}"
    attempts: list[LLMResponse] = []
    last_error: Exception | None = None
    prompt = user

    for _ in range(max_attempts):
        answer = call_llm(full_system, prompt, providers, client_factory, max_tokens)
        attempts.append(answer)
        if answer.finish_reason == "length":
            # Cut by max_tokens: asking again with the same limit fails the same way.
            raise StructuredOutputError(
                f"Answer cut at max_tokens={max_tokens} ({answer.provider}). "
                "Raise max_tokens or send less per call."
            )
        try:
            value = schema.model_validate_json(extract_json(answer.text))
        except (ValueError, ValidationError) as error:
            # ValidationError is a subclass of ValueError; both are listed for clarity.
            logger.warning("Invalid JSON from %s: %s", answer.provider, error)
            last_error = error
            prompt = (
                f"{user}\n\n"
                f"Your previous answer was:\n{answer.text}\n\n"
                f"It is invalid:\n{error}\n\n"
                "Answer again with one valid JSON object only."
            )
            continue
        return StructuredResponse(value=value, attempts=attempts)

    raise StructuredOutputError(
        f"No valid JSON after {max_attempts} attempts. Last error: {last_error}"
    )
