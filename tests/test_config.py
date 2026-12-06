"""Tests for reading settings from environment variables."""

import pytest

from ai_act_agent.config import get_required_env


def test_returns_value_when_variable_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_ACT_AGENT_TEST_VAR", "secret-value")
    assert get_required_env("AI_ACT_AGENT_TEST_VAR") == "secret-value"


def test_raises_when_variable_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_ACT_AGENT_TEST_VAR", raising=False)
    with pytest.raises(RuntimeError, match="AI_ACT_AGENT_TEST_VAR"):
        get_required_env("AI_ACT_AGENT_TEST_VAR")


def test_raises_when_variable_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_ACT_AGENT_TEST_VAR", "")
    with pytest.raises(RuntimeError):
        get_required_env("AI_ACT_AGENT_TEST_VAR")
