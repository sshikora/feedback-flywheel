"""The promotion gate, with the thresholds the run config set before training.

A candidate must beat the version it would replace: its own base model for the first
version, the live version after that. Four checks, all from stored results:

- chrF++ on the eval set is higher, beyond the 95% interval.
- The judge prefers it at least as often as the run config requires.
- chrF++ on the guard set is not lower beyond the 95% interval.
- A blind human round that scored both side by side does not find it worse on adequacy
  or fluency beyond the 95% interval. With about 100 sentences this is a veto, not proof.

Any failed check fails the gate. A check that has no results yet leaves the gate
waiting, and nothing is recorded. The positioning table against the app's compare
models is reported beside the gate and never decides it.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from flywheel.evals import metrics
from flywheel.evals.config import EvalConfig, RatingSettings
from flywheel.evals.rating import trusted_ratings
from flywheel.evals.report import TRAITS, EvalInputs, stored_outputs
from flywheel.schema import HumanRating, ModelRecord
from flywheel.train.config import GateConfig

Outcome = Literal["pass", "fail", "waiting"]
MIN_HUMAN_SHARE = 0.9  # of the planned sentences, scored for both models


class GateError(ValueError):
    """The inputs cannot be gated as given, such as an eval of the wrong pair."""


@dataclass(frozen=True)
class Check:
    name: str
    rule: str
    outcome: Outcome | Literal["skipped"]
    measured: dict[str, Any]

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rule": self.rule,
            "outcome": self.outcome,
            "measured": self.measured,
        }


def weights_to_beat(record: ModelRecord, live: ModelRecord | None) -> str:
    """The live version, or before any version is live, the candidate's own base model."""
    return f"run:{live.id}" if live is not None else f"hf:{record.base_model}"


def pair_in(config: EvalConfig, record: ModelRecord, against: str) -> tuple[str, str]:
    """The eval's model ids for the candidate and the version it must beat."""
    if config.purpose != "candidate":
        raise GateError(f"{config.name} is not a candidate run")
    tested = next(m for m in config.models if m.role == "base")
    other = next(m for m in config.models if m.role == "compare")
    if tested.weights != f"run:{record.id}":
        raise GateError(f"{config.name} tests {tested.weights or tested.id}, not run:{record.id}")
    if other.weights != against:
        raise GateError(
            f"{config.name} compares with {other.weights or other.id}; the gate needs {against}"
        )
    return tested.id, other.id


def chrf_check(report: Mapping[str, Any]) -> Check:
    gain = report["candidate"]["chrf_gain"]
    return Check(
        "chrF++",
        f"higher on {report['eval_set']} beyond the 95% interval",
        "pass" if gain["low"] > 0 else "fail",
        {"gain": dict(gain), "sentences": report["sentences"]},
    )


def judge_check(report: Mapping[str, Any], gate: GateConfig) -> Check:
    rate = report["candidate"]["judge_win_rate"]
    rule = f"judge win rate at least {gate.min_judge_win_rate:.0%}"
    if rate is None:
        return Check("judge", rule, "waiting", {})
    outcome: Outcome = "pass" if rate["value"] >= gate.min_judge_win_rate else "fail"
    return Check("judge", rule, outcome, {"win_rate": dict(rate)})


def guard_check(guard_set: str, report: Mapping[str, Any] | None) -> Check:
    """Waits until the pair has been run on the guard set."""
    rule = f"chrF++ on {guard_set} not lower beyond the 95% interval"
    if report is None:
        return Check("guard set", rule, "waiting", {})
    gain = report["candidate"]["chrf_gain"]
    return Check(
        "guard set",
        rule,
        "fail" if gain["high"] < 0 else "pass",
        {"gain": dict(gain), "sentences": report["sentences"]},
    )


def human_check(
    ratings: Iterable[HumanRating],
    tested: str,
    against: str,
    settings: RatingSettings,
    resamples: int,
    seed: str,
    required: bool | Literal["after"],
    sentences: int | None = None,
) -> Check:
    """Paired by sentence, from rounds that scored both models blind, side by side.

    With `required` set to "after", the gate skips this check and the same rule is
    applied later to the audit round, through `flywheel audit decide`.
    """
    rule = "adequacy and fluency not lower beyond the 95% interval, in one blind round"
    if required == "after":
        return Check("human", "audited after release, with the same rule", "skipped", {})
    if not required:
        return Check("human", "not required by this run config", "skipped", {})
    trusted = [r for r in trusted_ratings(ratings, settings.min_check_pass) if r.check is None]
    rounds = {r.round for r in trusted if r.model_id == tested} & {
        r.round for r in trusted if r.model_id == against
    }
    scores: dict[tuple[str, str], list[HumanRating]] = defaultdict(list)
    for r in trusted:
        if r.round in rounds and r.model_id in (tested, against):
            scores[(r.model_id, r.segment_id)].append(r)
    shared = sorted(
        {segment for model, segment in scores if model == tested}
        & {segment for model, segment in scores if model == against}
    )
    needed = int(np.ceil((sentences or settings.sentences) * MIN_HUMAN_SHARE))
    measured: dict[str, Any] = {"rounds": sorted(rounds), "sentences": len(shared)}
    if len(shared) < needed:
        measured["needed"] = needed
        return Check("human", rule, "waiting", measured)

    def means(model: str, trait: str) -> metrics.Values:
        return np.array(
            [np.mean([getattr(r, trait) for r in scores[(model, s)]]) for s in shared], dtype=float
        )

    weights = metrics.resample_weights(len(shared), resamples, f"{seed}|gate|human")
    lower = False
    for trait in TRAITS:
        difference = metrics.difference_interval(
            means(tested, trait), means(against, trait), weights
        )
        measured[f"{trait}_difference"] = _interval_from(difference)
        lower = lower or difference.high < 0
    return Check("human", rule, "fail" if lower else "pass", measured)


def _interval_from(interval: metrics.Interval) -> dict[str, float]:
    return {key: round(value, 3) for key, value in interval._asdict().items()}


def decide(checks: Iterable[Check]) -> Outcome:
    outcomes = {check.outcome for check in checks}
    if "fail" in outcomes:
        return "fail"
    return "waiting" if "waiting" in outcomes else "pass"


def positioning(candidate: EvalInputs, tested: str, production: EvalInputs) -> list[dict[str, Any]]:
    """chrF++ against the app's compare models on the sentences both runs translated.

    Paired by sentence, so a hard sentence counts against both sides of each gap.
    """
    if candidate.config.eval_set != production.config.eval_set:
        raise GateError("positioning needs both runs on the same eval set")
    ours = stored_outputs(candidate)
    theirs = stored_outputs(production)
    covered = {s for m, s in candidate.translations if m == tested} & {
        s for _, s in production.translations
    }
    segments = [s for s in candidate.segments if s.id in covered]
    if not segments:
        raise GateError("the candidate and production runs share no translated sentences")
    references = [s.reference for s in segments]
    config = production.config
    weights = metrics.resample_weights(len(segments), config.resamples, f"{config.seed}|position")
    mine = metrics.chrf_stats([ours.get((tested, s.id), "") for s in segments], references)
    rows: list[dict[str, Any]] = [
        {
            "model": tested,
            "chrf": _interval_from(metrics.chrf_interval(mine, weights)),
            "gap": None,
        }
    ]
    for model in config.model_ids("compare"):
        stats = metrics.chrf_stats([theirs.get((model, s.id), "") for s in segments], references)
        rows.append(
            {
                "model": model,
                "chrf": _interval_from(metrics.chrf_interval(stats, weights)),
                "gap": _interval_from(metrics.chrf_difference(mine, stats, weights)),
            }
        )
    rows.sort(key=lambda row: row["chrf"]["value"], reverse=True)
    return rows


def render(result: Mapping[str, Any]) -> str:
    """The challenger report as Markdown."""
    verdict = {
        "pass": "passed the gate",
        "fail": "failed the gate",
        "waiting": "is waiting on a check",
    }[result["outcome"]]
    lines = [
        f"# Challenger report: {result['model']}",
        "",
        f"**{result['model']} {verdict}** against `{result['against']}`.",
        "",
        f"Thresholds from `{result['run_config']}`, sha256 `{result['run_config_hash'][:12]}`, "
        "set before training.",
        "",
        "| Check | Rule | Result | Measured |",
        "|---|---|---|---|",
        *(
            f"| {c['name']} | {c['rule']} | {c['outcome']} | {_measured(c['measured'])} |"
            for c in result["checks"]
        ),
        "",
    ]
    if result.get("positioning"):
        lines += [
            "## Against the app's compare models",
            "",
            "Positioning, not part of the gate. The gap is the candidate minus each model.",
            "",
            "| Model | chrF++ | Gap |",
            "|---|---|---|",
            *(
                f"| {row['model']} | {_range(row['chrf'])} | "
                f"{_range(row['gap'], signed=True) if row['gap'] else ''} |"
                for row in result["positioning"]
            ),
            "",
        ]
    return "\n".join(lines)


def _range(interval: Mapping[str, float], signed: bool = False) -> str:
    sign = "+" if signed else ""
    return (
        f"{interval['value']:{sign}.2f} [{interval['low']:{sign}.2f}, {interval['high']:{sign}.2f}]"
    )


def _measured(measured: Mapping[str, Any]) -> str:
    parts = []
    for key, value in measured.items():
        if isinstance(value, Mapping) and key == "win_rate":
            parts.append(f"win rate {value['value']:.0%} [{value['low']:.0%}, {value['high']:.0%}]")
        elif isinstance(value, Mapping):
            parts.append(f"{key.replace('_', ' ')} {_range(value, signed=True)}")
        elif isinstance(value, list):
            parts.append(f"{key} {', '.join(value) or 'none'}")
        else:
            parts.append(f"{key} {value}")
    return "; ".join(parts) or "not measured yet"
