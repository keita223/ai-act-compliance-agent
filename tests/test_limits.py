"""Tests for the demo limits, with a fake clock: no sleep."""

import threading

import pytest

from ai_act_agent.limits import HOUR_S, DemoLimits, SlidingWindow, limits_from_env


@pytest.fixture
def now() -> list[float]:
    """A fake clock: tests move time with now[0] += seconds."""
    return [0.0]


def make_limits(now, per_ip=3, per_day=100, max_concurrent=2) -> DemoLimits:
    return DemoLimits(per_ip, per_day, max_concurrent, clock=lambda: now[0])


def test_sliding_window_docstring_example() -> None:
    window = SlidingWindow(limit=2, window_s=10)
    window.record("a", 0)
    window.record("a", 4)
    assert window.retry_after("a", 5) == 5.0  # the event at 0 leaves at 10
    assert window.retry_after("a", 10) is None
    assert window.retry_after("b", 5) is None  # another key


def test_idle_keys_are_forgotten() -> None:
    window = SlidingWindow(limit=1, window_s=10)
    window.record("1.2.3.4", 0)
    window.retry_after("1.2.3.4", 20)
    window.retry_after("5.6.7.8", 20)  # never seen: must not create an entry
    assert window.events == {}


def test_per_ip_limit(now) -> None:
    limits = make_limits(now)
    for _ in range(3):
        assert limits.admit("1.1.1.1") is None
        now[0] += 60
    refusal = limits.admit("1.1.1.1")
    assert refusal.status_code == 429
    assert "3 audits per hour" in refusal.message
    assert refusal.retry_after_s == HOUR_S - 180  # first audit at 0, now 180
    assert limits.admit("2.2.2.2") is None  # another visitor still passes


def test_same_ip_passes_again_after_an_hour(now) -> None:
    limits = make_limits(now, per_ip=1)
    assert limits.admit("1.1.1.1") is None
    now[0] += HOUR_S - 0.5
    assert limits.admit("1.1.1.1").retry_after_s == 1  # 0.5 s rounded up
    now[0] += 0.5
    assert limits.admit("1.1.1.1") is None


def test_daily_refusal_uses_no_per_ip_place(now) -> None:
    limits = make_limits(now, per_ip=3, per_day=2)
    assert limits.admit("a") is None
    assert limits.admit("b") is None
    refusal = limits.admit("c")
    assert "daily limit" in refusal.message
    assert "c" not in limits.per_ip.events  # refused: nothing recorded


def test_per_ip_refusal_uses_no_daily_place(now) -> None:
    limits = make_limits(now, per_ip=1, per_day=2)
    assert limits.admit("a") is None
    assert limits.admit("a") is not None  # per-IP refusal
    assert limits.admit("b") is None  # the daily budget still has 1 place


def test_concurrency(now) -> None:
    limits = make_limits(now, max_concurrent=2)
    assert limits.try_start() and limits.try_start()
    assert limits.try_start() is False
    limits.finish()
    assert limits.try_start() is True


def test_finishing_more_than_started_is_a_bug(now) -> None:
    limits = make_limits(now)
    with pytest.raises(ValueError):  # BoundedSemaphore catches the extra release
        limits.finish()


def test_admit_is_thread_safe(now) -> None:
    limits = make_limits(now, per_ip=5, per_day=1000)
    start = threading.Barrier(20)
    accepted: list[bool] = []

    def visit() -> None:
        start.wait()  # all threads call admit at the same moment
        accepted.append(limits.admit("1.1.1.1") is None)

    threads = [threading.Thread(target=visit) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert accepted.count(True) == 5


def test_limits_from_env(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_AUDITS_PER_IP_PER_HOUR", "7")
    monkeypatch.delenv("DEMO_AUDITS_PER_DAY", raising=False)
    limits = limits_from_env()
    assert limits.per_ip.limit == 7
    assert limits.daily.limit == 100  # default
