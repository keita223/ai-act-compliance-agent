"""Tests for the LLM client: fallback logic, without network or API keys."""

from types import SimpleNamespace
from typing import Literal

import httpx2
import openai
import pytest
from pydantic import BaseModel

from ai_act_agent.llm import (
    AllProvidersFailedError,
    Provider,
    StructuredOutputError,
    call_llm,
    call_llm_json,
    extract_json,
)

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


def fake_response(text: str) -> SimpleNamespace:
    """Mimic the shape of a chat completion: choices[0].message.content + usage."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
    )


class FakeClient:
    """Imitates `client.chat.completions.create` and records the calls.

    Give one outcome (returned at every call) or several (one per call, the
    last one is repeated). An outcome is an answer text or an exception.
    """

    def __init__(self, *outcomes: Exception | str) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return fake_response(outcome)


def factory_for(clients: dict[str, FakeClient]):
    """Return a client_factory that gives each provider its fake client."""
    return lambda provider, api_key: clients[provider.name]


@pytest.fixture
def both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    monkeypatch.setenv("TEST_KEY_B", "key-b")


def test_first_provider_answers(both_keys: None) -> None:
    clients = {"a": FakeClient("hello from a"), "b": FakeClient("hello from b")}

    answer = call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))

    assert answer.text == "hello from a"
    assert answer.provider == "a"
    assert answer.model == "model-a"
    assert (answer.input_tokens, answer.output_tokens) == (12, 3)
    assert answer.latency_s >= 0
    assert clients["b"].calls == []  # no need to call the second one


def test_sends_system_and_user_messages(both_keys: None) -> None:
    clients = {"a": FakeClient("ok")}

    call_llm(
        "the rules", "the question", [PROVIDER_A], factory_for(clients), max_tokens=50
    )

    sent = clients["a"].calls[0]
    assert sent["model"] == "model-a"
    assert sent["max_tokens"] == 50
    assert sent["messages"] == [
        {"role": "system", "content": "the rules"},
        {"role": "user", "content": "the question"},
    ]


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_provider_error_falls_back(both_keys: None, status_code: int) -> None:
    clients = {
        "a": FakeClient(status_error(status_code)),
        "b": FakeClient("hello from b"),
    }

    answer = call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))

    assert answer.provider == "b"
    assert answer.text == "hello from b"


def test_connection_error_falls_back(both_keys: None) -> None:
    request = httpx2.Request("POST", "https://a.test/v1/chat/completions")
    clients = {
        "a": FakeClient(openai.APIConnectionError(request=request)),
        "b": FakeClient("ok"),
    }

    answer = call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))

    assert answer.provider == "b"


def test_missing_key_skips_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_KEY_A", raising=False)
    monkeypatch.setenv("TEST_KEY_B", "key-b")
    clients = {"a": FakeClient("should not be used"), "b": FakeClient("hello from b")}

    answer = call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))

    assert answer.provider == "b"
    assert clients["a"].calls == []


def test_bad_request_is_raised_without_fallback(both_keys: None) -> None:
    clients = {"a": FakeClient(status_error(400)), "b": FakeClient("hello from b")}

    with pytest.raises(openai.BadRequestError):
        call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))

    assert clients["b"].calls == []  # our bug must not be hidden


def test_all_providers_fail(both_keys: None) -> None:
    clients = {"a": FakeClient(status_error(429)), "b": FakeClient(status_error(503))}

    with pytest.raises(
        AllProvidersFailedError, match="a: RateLimitError; b: InternalServerError"
    ):
        call_llm("sys", "question", [PROVIDER_A, PROVIDER_B], factory_for(clients))


# --- Structured outputs -------------------------------------------------------


class Weather(BaseModel):
    """Small schema unrelated to the AI Act: we test the mechanism only."""

    city: str
    sky: Literal["sunny", "cloudy", "rainy"]


VALID = '{"city": "Paris", "sky": "sunny"}'
INVALID = '{"city": "Paris", "sky": "foggy"}'  # "foggy" is not allowed


@pytest.mark.parametrize(
    "text",
    [
        VALID,
        f"```json\n{VALID}\n```",
        f"Here is the answer: {VALID} Hope it helps.",
    ],
)
def test_extract_json_finds_the_object(text: str) -> None:
    assert extract_json(text) == VALID


@pytest.mark.parametrize("text", ["no json here", "} reversed {", ""])
def test_extract_json_without_object_raises(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json(text)


def test_call_llm_json_valid_first_time(both_keys: None) -> None:
    clients = {"a": FakeClient(f"```json\n{VALID}\n```")}

    result = call_llm_json(
        "sys", "weather?", Weather, [PROVIDER_A], factory_for(clients)
    )

    assert result.value == Weather(city="Paris", sky="sunny")
    assert len(result.attempts) == 1
    system_sent = clients["a"].calls[0]["messages"][0]["content"]
    assert '"sky"' in system_sent  # the schema is in the system prompt


def test_call_llm_json_retries_with_the_error(both_keys: None) -> None:
    clients = {"a": FakeClient(INVALID, VALID)}

    result = call_llm_json(
        "sys", "weather?", Weather, [PROVIDER_A], factory_for(clients)
    )

    assert result.value.sky == "sunny"
    assert len(result.attempts) == 2
    retry_prompt = clients["a"].calls[1]["messages"][1]["content"]
    assert "weather?" in retry_prompt  # original question kept
    assert "foggy" in retry_prompt  # previous answer sent back
    assert "sky" in retry_prompt  # Pydantic error message sent back


def test_call_llm_json_gives_up_after_max_attempts(both_keys: None) -> None:
    clients = {"a": FakeClient("not json at all")}

    with pytest.raises(StructuredOutputError, match="2 attempts"):
        call_llm_json("sys", "weather?", Weather, [PROVIDER_A], factory_for(clients))

    assert len(clients["a"].calls) == 2  # never more calls than allowed
