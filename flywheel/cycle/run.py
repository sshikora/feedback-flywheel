"""One pass of the loop, moved forward as far as it can go each time it runs.

The stages are: load votes and build a snapshot; decide whether to train; train;
evaluate against the live version; apply the gate; go live; and wait for the
audit. Progress is saved after every stage, so a scheduled run that finds a job
still training just records that and stops, and the next run carries on. A step
that would spend money runs only with `spend` set, and only inside the budget.

The steps themselves are passed in, so this module holds the order and the
rules, and the command line supplies the real work. Each language has its own
state, and its own pass, one language after another.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from flywheel.storage import write_json

Stage = Literal["idle", "training", "evaluating", "gating", "audit"]
TrainStatus = Literal["running", "completed", "failed"]


class CycleState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Stage = "idle"
    run: str | None = None
    dataset: str | None = None
    against: str | None = None
    started_at: datetime | None = None
    counted: int | None = None
    """The last count toward the trigger: new votes and picks cleared for training."""
    counted_in: str | None = None
    """The snapshot that count came from."""
    log: list[str] = []

    @classmethod
    def load(cls, path: Path) -> "CycleState":
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def save(self, path: Path) -> None:
        write_json(path, self.model_dump(mode="json"))

    def note(self, message: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
        self.log = [*self.log[-49:], f"{stamp} {message}"]


@dataclass(frozen=True)
class Steps:
    """The work behind each stage. Each one is safe to call again after a failure."""

    refresh_data: Callable[[], str]
    """Load the newest votes, curate and build the snapshot. Returns its hash."""
    new_votes: Callable[[str], int]
    """Votes and picks cleared for training in this snapshot that the live model never saw."""
    live: Callable[[], str | None]
    """The live version's id, or None before any version has passed the gate."""
    next_name: Callable[[], str]
    write_configs: Callable[[str, str, str | None], None]
    """Write the run, eval and guard configs for a run, its snapshot and its opponent."""
    estimate_training: Callable[[str], float]
    """Upload the training file and get Together's price. Free, but sends the data."""
    start_training: Callable[[str], None]
    training_status: Callable[[str], TrainStatus]
    evaluate: Callable[[str], bool]
    """Translate, judge and report. True once the results are complete."""
    gate: Callable[[str], Literal["pass", "fail", "waiting"]]
    go_live: Callable[[str], None]
    write_audit: Callable[[str], str | None]
    """Send out the blind audit, and say where it went. None: the run's gate already
    had a speaker's check before release, so there is no audit after it."""
    audit_done: Callable[[str], bool]
    spent_this_month: Callable[[], float]
    """On every language, against the shared budget."""
    record_spend: Callable[[str, str, float], None]
    spent_on_language: Callable[[], float] = lambda: 0.0
    """On this language, against its own cap."""


@dataclass
class Settings:
    min_new_votes: int
    monthly_usd: float
    """The budget every language shares."""
    eval_usd: float
    spend: bool
    messages: list[str] = field(default_factory=list)
    language_usd: float | None = None
    """This language's cap inside the shared budget. None: only the shared budget."""


def advance(state_path: Path, steps: Steps, settings: Settings) -> CycleState:
    """Move the loop forward until it has to wait. Returns the saved state."""
    state = CycleState.load(state_path)

    def say(message: str) -> None:
        settings.messages.append(message)
        state.note(message)
        state.save(state_path)

    while True:
        if state.stage == "idle":
            if not _start_run(state, steps, settings, say):
                return state
        elif state.stage == "training":
            assert state.run is not None
            status = steps.training_status(state.run)
            if status == "running":
                say(f"{state.run} is still training")
                return state
            if status == "failed":
                say(f"{state.run} failed at Together; back to idle")
                state.stage, state.run = "idle", None
                state.save(state_path)
                return state
            state.stage = "evaluating"
            say(f"{state.run} finished training")
        elif state.stage == "evaluating":
            assert state.run is not None
            if not settings.spend:
                say(f"{state.run} is ready to evaluate; run with spending allowed")
                return state
            if not steps.evaluate(state.run):
                say(f"{state.run} is still being evaluated")
                return state
            steps.record_spend(state.run, "evaluation", settings.eval_usd)
            state.stage = "gating"
            say(f"{state.run} evaluated")
        elif state.stage == "gating":
            assert state.run is not None
            outcome = steps.gate(state.run)
            if outcome == "waiting":
                say(f"{state.run} is waiting on a gate check")
                return state
            if outcome == "fail":
                say(f"{state.run} failed the gate and stays offline")
                state.stage, state.run = "idle", None
                state.save(state_path)
                return state
            steps.go_live(state.run)
            where = steps.write_audit(state.run)
            if where is None:
                say(f"{state.run} passed the gate, with a speaker's check, and is live")
                state.stage, state.run = "idle", None
                state.save(state_path)
                return state
            state.stage = "audit"
            say(f"{state.run} passed the gate and is live; audit {where}")
        elif state.stage == "audit":
            assert state.run is not None
            if not steps.audit_done(state.run):
                say(f"{state.run} is live, waiting for its audit")
                return state
            say(f"{state.run}'s audit is decided")
            state.stage, state.run = "idle", None
            state.save(state_path)


def _start_run(
    state: CycleState, steps: Steps, settings: Settings, say: Callable[[str], None]
) -> bool:
    """Start a run if there is enough new to learn from and money to do it."""
    dataset = steps.refresh_data()
    new = steps.new_votes(dataset)
    state.counted, state.counted_in = new, dataset
    if new < settings.min_new_votes:
        say(
            f"{new} new votes and picks cleared for training, {settings.min_new_votes} needed; "
            "nothing to do"
        )
        return False
    spent = steps.spent_this_month()
    left = settings.monthly_usd - spent
    if left < settings.eval_usd:
        say(f"${spent:.2f} of ${settings.monthly_usd:.2f} spent this month; waiting for next month")
        return False
    if settings.language_usd is not None:
        here = steps.spent_on_language()
        left = min(left, settings.language_usd - here)
        if left < settings.eval_usd:
            say(
                f"${here:.2f} of this language's ${settings.language_usd:.2f} spent this month; "
                "waiting for next month"
            )
            return False
    if not settings.spend:
        say(f"{new} new votes and picks; a run would start here with spending allowed")
        return False
    name = steps.next_name()
    against = steps.live()
    steps.write_configs(name, dataset, against)
    price = steps.estimate_training(name)
    if price + settings.eval_usd > left:
        say(
            f"{name} would cost ${price:.2f} plus ${settings.eval_usd:.2f} to evaluate; "
            f"${left:.2f} is left"
        )
        return False
    steps.start_training(name)
    steps.record_spend(name, "training", price)
    state.stage, state.run, state.dataset, state.against = "training", name, dataset, against
    state.started_at = datetime.now(UTC)
    say(
        f"started {name} on {new} new votes, ${price:.2f} to train, "
        f"against {against or 'the base model'}"
    )
    return True
