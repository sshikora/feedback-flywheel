"""The cold-start test: how long a sleeping model takes to answer, and to answer again.

Each start waits until no container is running, so it is truly cold. Then it
times three things, as the app would see them:

- ready: from the wake-up request until the endpoint answers its health check
- first: the first translation after that
- warm: further translations while the container is up

The spend is estimated from the time a container was up, at the full rate for its
GPU, CPU and memory, and the test stops before a start could pass its limit.
"""

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from flywheel.evals.modal_host import SAMPLING

HEALTH_TIMEOUT_SECONDS = 30.0
ANSWER_TIMEOUT_SECONDS = 45.0  # a warm answer takes about 4 seconds
MAX_TOKENS = 512
SHUTDOWN_SECONDS = 15.0  # a container is billed a little after its last request
# A stopping container leaves the list before it stops answering, and a wake-up
# that reaches it looks ready, then drops the next request. Wait this long after.
SETTLE_SECONDS = 30.0


class StartFailed(Exception):
    """The endpoint did not become ready within its limit."""


@dataclass
class Start:
    ready_s: float
    first_s: float
    warm_s: list[float]
    up_s: float
    answers: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "ready_s": round(self.ready_s, 2),
            "first_s": round(self.first_s, 2),
            "warm_s": [round(s, 2) for s in self.warm_s],
            "up_s": round(self.up_s, 2),
            "answers": self.answers,
        }


@dataclass
class Probe:
    client: httpx.Client
    url: str
    key: str
    model: str
    start_limit_s: float
    clock: Callable[[], float] = time.monotonic
    pause: Callable[[float], None] = time.sleep

    def ready(self) -> float:
        """Wake the endpoint and wait for its health check. Returns the seconds taken."""
        started = self.clock()
        while self.clock() - started < self.start_limit_s:
            try:
                response = self.client.get(
                    f"{self.url}/health", timeout=HEALTH_TIMEOUT_SECONDS, follow_redirects=True
                )
                if response.status_code == 200:
                    return self.clock() - started
            except httpx.HTTPError:
                pass
            self.pause(1.0)
        raise StartFailed(f"not ready after {self.start_limit_s:.0f} seconds")

    def translate(
        self, prompt: str, model: str | None = None, seed: int | None = None
    ) -> tuple[str, float]:
        """One answer, as the app would ask for it. Returns the text and seconds taken.

        `model` picks an adapter on an endpoint that serves several.
        """
        started = self.clock()
        response = self.client.post(
            f"{self.url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": model or self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
                **SAMPLING,
                **({"seed": seed} if seed is not None else {}),
            },
            timeout=ANSWER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        text = str(response.json()["choices"][0]["message"]["content"]).strip()
        return text, self.clock() - started

    def start(self, prompts: Sequence[str]) -> Start:
        """One cold start: wake, the first answer, then a warm answer per remaining prompt."""
        began = self.clock()
        ready = self.ready()
        first_text, first = self.translate(prompts[0])
        answers, warm = [first_text], []
        for prompt in prompts[1:]:
            text, seconds = self.translate(prompt)
            answers.append(text)
            warm.append(seconds)
        return Start(ready, first, warm, self.clock() - began + SHUTDOWN_SECONDS, answers)


def wait_until_cold(
    running: Callable[[], int],
    limit_s: float,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until the app has no container, so the next start is cold."""
    started = clock()
    while running() > 0:
        if clock() - started > limit_s:
            raise StartFailed(f"a container was still running after {limit_s:.0f} seconds")
        pause(5.0)
    pause(SETTLE_SECONDS)


def worst_start_usd(start_limit_s: float, requests: int, usd_per_second: float) -> float:
    """What one start can cost at most: its start limit, then every request at its limit."""
    return (start_limit_s + requests * ANSWER_TIMEOUT_SECONDS + SHUTDOWN_SECONDS) * usd_per_second


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def summarize(starts: Sequence[Start], setup: int, usd_per_second: float) -> dict[str, Any]:
    """Typical and near-worst times over the measured starts, leaving out setup starts."""
    measured = list(starts[setup:])
    if not measured:
        return {"starts": 0}
    warm = [s for start in measured for s in start.warm_s]

    def spread(values: Sequence[float]) -> dict[str, float]:
        return {
            "median": round(statistics.median(values), 2),
            "p90": round(_percentile(values, 0.9), 2),
            "max": round(max(values), 2),
        }

    return {
        "starts": len(measured),
        "setup_starts": setup,
        "ready_s": spread([s.ready_s for s in measured]),
        "first_s": spread([s.first_s for s in measured]),
        "cold_answer_s": spread([s.ready_s + s.first_s for s in measured]),
        "warm_s": spread(warm) if warm else None,
        "up_s_per_start": round(statistics.mean(s.up_s for s in measured), 1),
        "estimated_usd": round(sum(s.up_s for s in starts) * usd_per_second, 3),
    }


def drive_adapters(
    urls: dict[str, str],
    key: str,
    prompts: list[str],
    adapters: list[str],
    timed: int,
    snapshot_starts: int,
    start_limit: float,
    idle_seconds: float,
    workers: int,
) -> dict[str, Any]:
    """The adapter test, run where nothing sleeps: on a small Modal container.

    `urls` maps "plain" and "snapshot" to the two endpoints. Every adapter answers
    every prompt once, with a fixed seed, for the quality check; then answers are
    timed one at a time, on the same adapter and alternating; then the snapshot
    endpoint is started cold `snapshot_starts` times, the first of them making the
    snapshot. Answers come back raw, and the caller scores them.
    """
    from concurrent.futures import ThreadPoolExecutor

    results: dict[str, Any] = {}
    try:
        with httpx.Client() as client:
            plain = Probe(client, urls["plain"], key, adapters[0], start_limit)
            results["plain_ready_s"] = round(plain.ready(), 1)
            answers: dict[str, list[str]] = {}
            for name in adapters:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    answers[name] = list(
                        pool.map(lambda p, n=name: plain.translate(p, n, seed=1)[0], prompts)
                    )
            results["answers"] = answers
            sample = prompts[:timed]
            results["timed_s"] = {
                "same_adapter": [round(plain.translate(p, adapters[0])[1], 2) for p in sample],
                "alternating": [
                    round(plain.translate(p, adapters[i % len(adapters)])[1], 2)
                    for i, p in enumerate(sample)
                ],
            }
            snap = Probe(client, urls["snapshot"], key, adapters[0], start_limit)
            starts = []
            for index in range(snapshot_starts):
                # This container can't list Modal's containers, so it waits out
                # the idle window and the shutdown instead.
                time.sleep(idle_seconds + SHUTDOWN_SECONDS + SETTLE_SECONDS)
                ready = snap.ready()
                first = {name: round(snap.translate(prompts[0], name)[1], 2) for name in adapters}
                starts.append({"ready_s": round(ready, 1), "first_s": first, "setup": index == 0})
            results["snapshot_starts"] = starts
    except (StartFailed, httpx.HTTPError) as err:
        results["stopped"] = f"failed: {type(err).__name__}: {err}"
    return results
