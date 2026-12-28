"""The cold-start test's timing and budget logic, against a fake endpoint and clock."""

from datetime import UTC, datetime

import httpx
import pytest
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.registry.store import Registry
from flywheel.schema import ModelRecord
from flywheel.serve import coldstart


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def endpoint(clock: Clock, wake_s: float, answer_s: float, requests: list[httpx.Request]):
    """A sleeping endpoint: health fails until `wake_s` has passed, then answers take time."""

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/health":
            clock.advance(1.0)
            return httpx.Response(200 if clock.now >= wake_s else 503)
        clock.advance(answer_s)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Maayong buntag "}}]})

    return httpx.MockTransport(handle)


def probe(clock: Clock, wake_s: float = 20.0, answer_s: float = 3.0, limit: float = 600.0):
    requests: list[httpx.Request] = []
    client = httpx.Client(transport=endpoint(clock, wake_s, answer_s, requests))
    return (
        coldstart.Probe(client, "https://serve", "key", "flywheel", limit, clock, clock.advance),
        requests,
    )


def test_a_start_times_the_wake_up_the_first_answer_and_warm_answers():
    clock = Clock()
    tester, requests = probe(clock)
    start = tester.start(["one", "two", "three"])
    assert start.ready_s == pytest.approx(20.0, abs=1.5)
    assert start.first_s == 3.0
    assert start.warm_s == [3.0, 3.0]
    assert start.answers == ["Maayong buntag"] * 3
    assert start.up_s == pytest.approx(clock.now + coldstart.SHUTDOWN_SECONDS)
    sent = [r for r in requests if r.url.path == "/v1/chat/completions"]
    assert sent[0].headers["Authorization"] == "Bearer key"
    assert b'"enable_thinking":false' in sent[0].content


def test_a_start_that_never_wakes_fails_at_its_limit():
    clock = Clock()
    tester, _ = probe(clock, wake_s=10_000, limit=60)
    with pytest.raises(coldstart.StartFailed, match="60 seconds"):
        tester.ready()
    assert clock.now < 70


def test_the_test_waits_for_every_container_to_stop():
    clock = Clock()
    counts = iter([1, 1, 0])
    coldstart.wait_until_cold(lambda: next(counts), 300, clock, clock.advance)
    assert clock.now == 10 + coldstart.SETTLE_SECONDS
    with pytest.raises(coldstart.StartFailed, match="still running"):
        coldstart.wait_until_cold(lambda: 1, 30, clock, clock.advance)


def test_the_worst_start_covers_its_start_limit_and_every_request():
    worst = coldstart.worst_start_usd(600, 11, 0.001)
    seconds = 600 + 11 * coldstart.ANSWER_TIMEOUT_SECONDS + coldstart.SHUTDOWN_SECONDS
    assert worst == pytest.approx(seconds * 0.001)


def test_the_summary_leaves_out_setup_starts_but_counts_their_cost():
    def start(ready: float) -> coldstart.Start:
        return coldstart.Start(ready, 3.0, [2.0, 4.0], 100.0)

    summary = coldstart.summarize([start(120), start(10), start(12)], 1, 0.001)
    assert summary["starts"] == 2
    assert summary["ready_s"]["max"] == 12
    assert summary["cold_answer_s"]["median"] == 14
    assert summary["warm_s"]["median"] == 3.0
    assert summary["estimated_usd"] == 0.3
    assert coldstart.summarize([start(1)], 1, 0.001) == {"starts": 0}


def test_only_a_model_that_passed_the_gate_can_be_deployed(tmp_path):
    registry = Registry(tmp_path / "registry" / "registry.sqlite")
    registry.register(
        ModelRecord(
            id="cand-1",
            language="ceb",
            base_model="Org/Base",
            method="sft",
            dataset_hash="0" * 64,
            run_config="configs/runs/cand-1.toml",
            run_config_hash="1" * 64,
            provider="together",
            cost_usd=4.0,
            status="candidate",
            created_at=datetime(2026, 12, 11, tzinfo=UTC),
        )
    )
    registry.close()
    result = CliRunner().invoke(app, ["serve", "deploy", "cand-1", "--data-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "candidate" in result.output
