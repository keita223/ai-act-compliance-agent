"""Test doubles for the LLM client, shared by several test files."""

from types import SimpleNamespace

import httpx2
import openai

from ai_act_agent.llm import Provider

PROVIDER_A = Provider(
    name="a", base_url="https://a.test/v1", api_key_env="TEST_KEY_A", model="model-a"
)
PROVIDER_B = Provider(
    name="b", base_url="https://b.test/v1", api_key_env="TEST_KEY_B", model="model-b"
)


def status_error(status_code: int) -> openai.APIStatusError:
    """Build the error the SDK raises for an HTTP status (429, 400, 503...)."""
    request = httpx2.Request("POST", "https://test/v1/chat/completions")
    response = httpx2.Response(status_code, request=request)
    error_class = {
        429: openai.RateLimitError,
        400: openai.BadRequestError,
    }.get(status_code, openai.InternalServerError)
    return error_class(f"HTTP {status_code}", response=response, body=None)


def fake_response(text: str, finish_reason: str = "stop") -> SimpleNamespace:
    """Mimic the shape of a chat completion: choices[0].message.content + usage."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text), finish_reason=finish_reason
            )
        ],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
    )


class FakeClient:
    """Imitates `client.chat.completions.create` and records the calls.

    Give one outcome (returned at every call) or several (one per call, the
    last one is repeated). An outcome is an answer text or an exception.
    """

    def __init__(self, *outcomes: Exception | str | SimpleNamespace) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, SimpleNamespace):  # a prepared fake_response
            return outcome
        return fake_response(outcome)


def factory_for(clients: dict[str, FakeClient]):
    """Return a client_factory that gives each provider its fake client."""
    return lambda provider, api_key: clients[provider.name]
