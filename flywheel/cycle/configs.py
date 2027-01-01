"""The configs the cycle writes for each run, before it trains.

A run config from the template, with its snapshot, then an eval config and a guard
config that meet the version it must beat: the live one, or the base model before
any is live. They are written once and never rewritten, so the registry's hash of
the run config shows the gate was set before training.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from flywheel.cycle.config import AppModel, LanguagePlan, Onboarding
from flywheel.languages import Language

BASE_ID = "modal/qwen3.5-9b"


@dataclass(frozen=True)
class RunPaths:
    run: Path
    eval: Path
    guard: Path

    @classmethod
    def under(cls, root: Path, name: str) -> "RunPaths":
        return cls(
            root / "runs" / f"{name}.toml",
            root / f"eval.{name}.toml",
            root / f"guard.{name}.toml",
        )


def model_id(run: str) -> str:
    return f"flywheel/{run}"


def opponent(plan: LanguagePlan, against: str | None) -> tuple[str, str]:
    """The id and weights of the version a run must beat."""
    if against is None:
        return BASE_ID, plan.config.run.base_weights
    return model_id(against), f"run:{against}"


def _string(value: str) -> str:
    return json.dumps(value)


def release_check(
    configured: bool | Literal["after"], first: bool, judge_trusted: bool | None
) -> bool | Literal["after"]:
    """The speaker's check a run gets, from the language's setting and what is known.

    - A language's first version always gets the check before release.
    - A judge that didn't agree with the language's speakers in round 1 keeps it
      before release for every version.
    - The default, before release, lasts until round 1 has shown the judge agrees;
      then a version goes live on the automated checks and is audited after.
    - Otherwise the language's setting holds. A language added before 0025 has no
      round 1, so its setting holds as written.
    """
    if first or judge_trusted is False:
        return True
    if configured is True and judge_trusted:
        return "after"
    return configured


def run_toml(
    plan: LanguagePlan,
    name: str,
    dataset: str,
    human_check: bool | Literal["after"] | None = None,
) -> str:
    template, hp, gate = plan.config.run, plan.config.run.hyperparameters, plan.gate
    chosen = gate.human_check if human_check is None else human_check
    human = _string(chosen) if isinstance(chosen, str) else str(chosen).lower()
    lines = [
        "# Written by flywheel cycle before training. Do not edit: the registry holds its hash.",
        f"name = {_string(name)}",
        f"language = {_string(plan.code)}",
        f"description = {_string(plan.description)}",
        f"base_model = {_string(template.base_model)}",
        'method = "sft"',
        f"dataset = {_string(dataset)}",
        f"seed = {template.seed}",
        f"max_cost_usd = {template.max_cost_usd}",
        "",
        "[hyperparameters]",
        f"epochs = {hp.epochs}",
        f"learning_rate = {hp.learning_rate}",
        f"batch_size = {hp.batch_size}",
        f"lora_rank = {hp.lora_rank}",
        f"lora_alpha = {hp.lora_alpha}",
        "",
        "[gate]",
        f"min_judge_win_rate = {gate.min_judge_win_rate}",
        f"guard_set = {_string(gate.guard_set)}",
        f"human_check = {human}",
        "",
    ]
    return "\n".join(lines)


def picks_toml(name: str, live: str, rival: AppModel, max_cost_usd: float) -> str:
    """The translations behind a pick round: the live version and the rival, no judge."""
    lines = [
        "# Written by flywheel cycle: the two translations of each sentence in a pick round.",
        f"name = {_string(name)}",
        f"eval_set = {_string(name)}",
        f"max_cost_usd = {max_cost_usd}",
        "",
        "[[models]]",
        f"id = {_string(model_id(live))}",
        'role = "base"',
        'host = "modal"',
        f"weights = {_string(f'run:{live}')}",
        "",
        "[[models]]",
        f"id = {_string(rival.id)}",
        'role = "compare"',
        *(
            [f"reasoning_effort = {_string(rival.reasoning_effort)}"]
            if rival.reasoning_effort
            else []
        ),
        "",
    ]
    return "\n".join(lines)


def eval_toml(plan: LanguagePlan, name: str, against: str | None, eval_set: str) -> str:
    rival, weights = opponent(plan, against)
    evaluation = plan.config.evaluation
    lines = [
        "# Written by flywheel cycle: the new run against the version it must beat.",
        f"name = {_string(f'{name}-on-{eval_set}')}",
        'purpose = "candidate"',
        f"eval_set = {_string(eval_set)}",
        "resamples = 2000",
        'seed = "flywheel-v1"',
        f"max_cost_usd = {evaluation.max_cost_usd}",
        "max_output_ratio = 5.0",
        "",
        "[[models]]",
        f"id = {_string(model_id(name))}",
        'role = "base"',
        'host = "modal"',
        f"weights = {_string(f'run:{name}')}",
        "",
        "[[models]]",
        f"id = {_string(rival)}",
        'role = "compare"',
        'host = "modal"',
        f"weights = {_string(weights)}",
        "",
        "[judge]",
        'model = "claude-opus-5-5"',
        'family = "anthropic"',
        'effort = "low"',
        f"sentences = {evaluation.judge_sentences}",
        "",
        "[rating]",
        f"sentences = {evaluation.audit_sentences}",
        "checks = 5",
        "",
    ]
    return "\n".join(lines)


def write_once(path: Path, text: str) -> None:
    """Write a config the first time; afterwards it must not change."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{path} already exists with other settings")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_all(
    root: Path,
    plan: LanguagePlan,
    name: str,
    dataset: str,
    against: str | None,
    human_check: bool | Literal["after"] | None = None,
) -> RunPaths:
    paths = RunPaths.under(root, name)
    write_once(paths.run, run_toml(plan, name, dataset, human_check))
    write_once(paths.eval, eval_toml(plan, name, against, plan.eval_set))
    write_once(paths.guard, eval_toml(plan, name, against, plan.gate.guard_set))
    return paths


def baseline_path(root: Path, language: Language) -> Path:
    return root / f"eval.baseline-{language.pair}.toml"


def baseline_toml(language: Language, rules: Onboarding) -> str:
    """A new language's baseline: the base model against each of the app's models.

    Written once, before anything is translated, so its rating set and judge sample are
    fixed in advance like a run's gate.
    """
    lines = [
        "# Written by flywheel cycle for a new language. Do not edit.",
        f"name = {_string(f'baseline-{language.pair}')}",
        'purpose = "baseline"',
        f"eval_set = {_string(language.eval_set('devtest'))}",
        "resamples = 2000",
        'seed = "flywheel-v1"',
        f"max_cost_usd = {rules.baseline_usd}",
        "max_output_ratio = 5.0",
        "",
    ]
    for app_model in rules.app_models:
        lines += ["[[models]]", f"id = {_string(app_model.id)}", 'role = "compare"']
        if app_model.reasoning_effort:
            lines.append(f"reasoning_effort = {_string(app_model.reasoning_effort)}")
        lines.append("")
    lines += [
        "[[models]]",
        f"id = {_string(rules.base)}",
        'role = "base"',
        "",
        "[judge]",
        'model = "claude-opus-5-5"',
        'family = "anthropic"',
        'effort = "low"',
        f"sentences = {rules.judge_sentences}",
        "",
        "[rating]",
        f"sentences = {rules.rating_sentences}",
        "checks = 5",
        "",
    ]
    return "\n".join(lines)
