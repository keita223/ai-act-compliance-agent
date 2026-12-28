"""Tests for the LLM client: fallback logic, without network or API keys."""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from ai_act_agent.llm import AllProvidersFailedError, Provider, call_llm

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
    """Imitates `client.chat.completions.create` and records the calls."""

    def __init__(self, outcome: Exception | str) -> None:
        self.outcome = outcome
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return fake_response(self.outcome)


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
