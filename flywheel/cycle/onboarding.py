"""A new language's way from its file to its first live version (decision 0025).

`flywheel language add` writes the language's file with the status `onboarding`, and
each daily pass moves it forward as far as it can, as the cycle does for a live
language:

1. checks: FLORES-200 has the language, and the shared English text is stored
2. baseline: the base model and the app's models on FLORES devtest, and the judge
   on the base against each of them. A base already close to the best app model has
   nothing to learn, and the language stops with a report.
3. teacher: the teacher translates the shared English text
4. round 1, in the rater app: a speaker scores the baseline's translations and checks
   a sample of the teacher's. The teacher must pass, and the judge's agreement with
   the speaker is measured.
5. first: round 1 passed, and the language's first version goes through the daily
   cycle: trained on the teacher's translations, evaluated against the base model,
   gated, and checked by a speaker before release in the rater app. A first version
   that fails the gate stops the language with the gate's report.
6. live: the first version passed and the shared endpoint serves it. From here the
   cycle carries the language like any other.

The steps are passed in, so this module holds the order and the rules, and the
command line supplies the real work. Spending waits for `spend`, inside the shared
budget and the language's cap.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict

from flywheel.cycle.config import Onboarding
from flywheel.evals import metrics
from flywheel.evals.judge import score_pair
from flywheel.schema import EvalSegment, HumanRating, JudgeVerdict
from flywheel.storage import write_json

Stage = Literal["checks", "baseline", "teacher", "round1", "first", "live", "stopped"]
FirstVersion = Literal["waiting", "live", "failed"]


class Interval(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    low: float
    high: float


class Agreement(BaseModel):
    """How often the judge picked the side the speaker scored higher."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pairs: int
    agreed: int
    trusted: bool

    @property
    def rate(self) -> float | None:
        return self.agreed / self.pairs if self.pairs else None


class OnboardingState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Stage = "checks"
    published: bool = False
    headroom_chrf: float | None = None
    teacher_adequacy: Interval | None = None
    judge: Agreement | None = None
    reason: str | None = None
    log: list[str] = []

    @classmethod
    def load(cls, path: Path) -> "OnboardingState":
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def save(self, path: Path) -> None:
        write_json(path, self.model_dump(mode="json"))

    def note(self, message: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
        self.log = [*self.log[-49:], f"{stamp} {message}"]


class Round1(NamedTuple):
    """What a finished round 1 measured, before the rules are applied."""

    teacher_adequacy: metrics.Interval | None
    judge_pairs: int
    judge_agreed: int


@dataclass(frozen=True)
class Steps:
    """The work behind each stage. Each one is safe to call again after a failure.

    A step that can't finish yet returns what it is waiting for; None means done.
    """

    prepare: Callable[[], str | None]
    """Store the FLORES eval sets and write the baseline's config. Free."""
    baseline: Callable[[], str | None]
    """Translate, judge and report the baseline."""
    headroom: Callable[[], float]
    """The best app model's chrF++ minus the base model's, from the baseline's report."""
    teacher: Callable[[], str | None]
    """Translate the shared English text with the teacher."""
    publish_round1: Callable[[], tuple[bool, str]]
    """Send round 1 to the rater app. Returns whether it went out, and where or why not."""
    collect_round1: Callable[[], Round1 | str]
    """Round 1's measurements once speakers have finished it, or what it waits for."""
    close_round1: Callable[[], None]
    first_version: Callable[[], tuple[FirstVersion, str]]
    """Move the first version through the cycle. Returns where it stands, and its id or
    what it waits for."""
    spent_this_month: Callable[[], float]
    spent_on_language: Callable[[], float]
    record_spend: Callable[[str, float], None]


@dataclass
class Settings:
    rules: Onboarding
    monthly_usd: float
    """The budget every language shares."""
    language_usd: float
    """This language's cap inside it."""
    spend: bool
    messages: list[str] = field(default_factory=list)


def advance(state_path: Path, steps: Steps, settings: Settings) -> OnboardingState:
    """Move the language forward until it has to wait. Returns the saved state."""
    state = OnboardingState.load(state_path)
    rules = settings.rules

    def say(message: str) -> None:
        settings.messages.append(message)
        state.note(message)
        state.save(state_path)

    def stop(reason: str) -> OnboardingState:
        state.stage, state.reason = "stopped", reason
        say(f"stopped: {reason}")
        return state

    def can_spend(what: str, usd: float) -> bool:
        spent = steps.spent_this_month()
        if settings.monthly_usd - spent < usd:
            say(f"{what} needs ${usd:.2f}; ${spent:.2f} of ${settings.monthly_usd:.2f} is spent")
            return False
        here = steps.spent_on_language()
        if settings.language_usd - here < usd:
            say(
                f"{what} needs ${usd:.2f}; ${here:.2f} of this language's "
                f"${settings.language_usd:.2f} is spent"
            )
            return False
        if not settings.spend:
            say(f"{what} would spend up to ${usd:.2f}; run with spending allowed")
            return False
        return True

    while True:
        if state.stage == "checks":
            if (missing := steps.prepare()) is not None:
                say(f"waiting: {missing}")
                return state
            state.stage = "baseline"
            say("FLORES-200 has the language, and the shared English text is stored")
        elif state.stage == "baseline":
            if not can_spend("the baseline", rules.baseline_usd):
                return state
            if (waiting := steps.baseline()) is not None:
                say(f"baseline: {waiting}")
                return state
            steps.record_spend("baseline", rules.baseline_usd)
            state.headroom_chrf = round(steps.headroom(), 2)
            if state.headroom_chrf < rules.min_headroom_chrf:
                return stop(
                    f"the base model is {state.headroom_chrf:.2f} chrF++ below the best app "
                    f"model, under the {rules.min_headroom_chrf:.1f} needed, so it has too "
                    "little to learn"
                )
            state.stage = "teacher"
            say(f"baseline done: the base model is {state.headroom_chrf:.2f} chrF++ below the "
                "best app model")  # fmt: skip
        elif state.stage == "teacher":
            if not can_spend("the teacher", rules.teacher_usd):
                return state
            if (waiting := steps.teacher()) is not None:
                say(f"teacher: {waiting}")
                return state
            steps.record_spend("teacher", rules.teacher_usd)
            state.stage = "round1"
            say("the teacher translated the shared English text")
        elif state.stage == "round1":
            if not state.published:
                published, where = steps.publish_round1()
                if not published:
                    say(f"waiting: round 1 is ready, and {where}")
                    return state
                state.published = True
                say(f"round 1 is out: {where}")
            found = steps.collect_round1()
            if isinstance(found, str):
                settings.messages.append(f"waiting: {found}")
                return state
            if _decide(state, found, rules, steps, say, stop).stage == "stopped":
                return state
        elif state.stage == "first":
            outcome, said = steps.first_version()
            if outcome == "waiting":
                settings.messages.append(f"first version: {said}")
                return state
            if outcome == "failed":
                return stop(f"its first version, {said}, failed the gate; see its gate report")
            state.stage = "live"
            say(f"its first version, {said}, is live; the cycle carries the language from here")
            return state
        elif state.stage == "live":
            settings.messages.append("live; the cycle carries it")
            return state
        else:
            settings.messages.append(f"stopped: {state.reason}")
            return state


def _decide(
    state: OnboardingState,
    found: Round1,
    rules: Onboarding,
    steps: Steps,
    say: Callable[[str], None],
    stop: Callable[[str], OnboardingState],
) -> OnboardingState:
    trusted = found.judge_pairs >= rules.min_agreement_pairs and (
        found.judge_agreed / found.judge_pairs >= rules.min_judge_agreement
    )
    state.judge = Agreement(pairs=found.judge_pairs, agreed=found.judge_agreed, trusted=trusted)
    judge = (
        f"the judge agreed with the speaker on {found.judge_agreed} of {found.judge_pairs} "
        f"pairs, so it is {'trusted' if trusted else 'not trusted yet'}"
    )
    adequacy = found.teacher_adequacy
    steps.close_round1()
    if adequacy is None:
        return stop(f"round 1 has no teacher pairs scored; {judge}")
    state.teacher_adequacy = Interval(value=adequacy.value, low=adequacy.low, high=adequacy.high)
    scored = f"{adequacy.value:.2f} [{adequacy.low:.2f}, {adequacy.high:.2f}]"
    if adequacy.low < rules.min_teacher_adequacy:
        return stop(
            f"the teacher's pairs scored {scored} for adequacy, and the low end must reach "
            f"{rules.min_teacher_adequacy:.1f}; {judge}"
        )
    state.stage = "first"
    say(f"round 1 passed: the teacher's pairs scored {scored} for adequacy; {judge}")
    return state


# --- the rules ---


def teacher_adequacy(
    ratings: Iterable[HumanRating], resamples: int, seed: str
) -> metrics.Interval | None:
    """The teacher pairs' mean adequacy, each pair averaged over its raters, with a range."""
    by_pair: dict[str, list[int]] = defaultdict(list)
    for rating in ratings:
        if rating.check is None:
            by_pair[rating.segment_id].append(rating.adequacy)
    if not by_pair:
        return None
    values = np.array([np.mean(scores, dtype=float) for _, scores in sorted(by_pair.items())])
    weights = metrics.resample_weights(len(values), resamples, f"{seed}|teacher-check")
    return metrics.mean_interval(values, weights)


def judge_agreement(
    ratings: Iterable[HumanRating],
    base: str,
    app_models: Sequence[str],
    segments: Sequence[EvalSegment],
    outputs: Mapping[tuple[str, str], str],
    verdicts: Mapping[tuple[str, str, str], JudgeVerdict],
) -> tuple[int, int]:
    """On pairs where the speaker's adequacy differs, how often the judge picks that side.

    Each pair is one sentence, the base model and one app model. The judge picks a side
    only when both orders agree; a split counts against it. Pairs with the same answer,
    or a sentence the judge didn't see, are left out. Returns (pairs, agreed).
    """
    scores: dict[tuple[str, str], list[int]] = defaultdict(list)
    for rating in ratings:
        if rating.check is None:
            scores[(rating.model_id, rating.segment_id)].append(rating.adequacy)
    pairs = agreed = 0
    for segment in segments:
        mine = scores.get((base, segment.id))
        if not mine:
            continue
        for other in app_models:
            theirs = scores.get((other, segment.id))
            if not theirs or outputs.get((base, segment.id)) == outputs.get((other, segment.id)):
                continue
            speaker = float(np.mean(mine)) - float(np.mean(theirs))
            if speaker == 0:
                continue
            judged = score_pair([segment], base, other, dict(outputs), dict(verdicts))
            if not judged.scores:
                continue
            pairs += 1
            judge = judged.scores[0]
            agreed += (judge == 1.0 and speaker > 0) or (judge == 0.0 and speaker < 0)
    return pairs, agreed
