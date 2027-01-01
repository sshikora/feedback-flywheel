"""The cycle's settings: what every language shares, from one checked-in TOML file,
and what differs by language, from configs/languages.

Each run the cycle starts gets its own run config, written from these before
training and hashed into the registry, so its gate is still set in advance.
"""

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from flywheel import languages
from flywheel.datasets.config import NEVER_TRAIN_ON
from flywheel.languages import Language
from flywheel.train.config import GateConfig, Hyperparameters, Strict


class Budget(Strict):
    monthly_usd: float = Field(gt=0, description="Everything the cycle spends in a month.")
    eval_usd: float = Field(
        gt=0, description="Set aside for evaluating each run: Modal, the judge and serving setup."
    )


class RunTemplate(Strict):
    name_prefix: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    description: str = Field(min_length=1, description="With {source} and {target} names.")
    base_model: str = Field(min_length=1)
    base_weights: str = Field(pattern=r"^hf:.+$", description="For evaluating the first version.")
    seed: int
    max_cost_usd: float = Field(gt=0)
    hyperparameters: Hyperparameters


class Evaluation(Strict):
    judge_sentences: int = Field(ge=1)
    audit_sentences: int = Field(ge=10)
    max_cost_usd: float = Field(gt=0)


class AppModel(Strict):
    """One of the app's models, which a new language's base model must have room to reach."""

    id: str = Field(pattern=r"^[^/]+/.+$", description="An OpenRouter model id.")
    reasoning_effort: Literal["low"] | None = None


class Onboarding(Strict):
    """How a new language reaches its first speaker round (decision 0025).

    The rules here are set before any language is measured by them, and change only
    by an edit to 0025.
    """

    base: str = Field(pattern=r"^[^/]+/.+$", description="The base model, on OpenRouter.")
    app_models: list[AppModel] = Field(min_length=1)
    min_headroom_chrf: float = Field(
        gt=0, description="How far the base must sit below the best app model on FLORES devtest."
    )
    judge_sentences: int = Field(ge=1)
    rating_sentences: int = Field(ge=10, description="FLORES sentences the speaker scores.")
    baseline_usd: float = Field(
        gt=0, description="Set aside for the baseline's translations and judge."
    )
    teacher_usd: float = Field(gt=0, description="The most the teacher may spend.")
    teacher_sample: int = Field(ge=10, description="Teacher pairs the speaker checks.")
    teacher_checks: int = Field(ge=1, description="Hidden good checks, and as many wrong ones.")
    min_teacher_adequacy: float = Field(
        ge=1, le=5, description="The lowest the 95% range of the pairs' adequacy may reach."
    )
    min_judge_agreement: float = Field(gt=0.5, le=1)
    min_agreement_pairs: int = Field(ge=1)


class Picks(Strict):
    """Pick rounds in the rater app, for a live language with a speaker (0025, step 5)."""

    sentences: int = Field(ge=10, description="New public sentences in each round.")
    checks: int = Field(ge=1, description="Hidden checks, a FLORES dev reference on one side.")
    rival: AppModel = Field(description="The app model the live version is paired with.")
    pool: int = Field(ge=100, description="Sentences drawn from each shared source for picks.")
    max_cost_usd: float = Field(gt=0, description="For the rival's translations of a round.")
    daily_usd: float = Field(
        gt=0, description="What one language's pick rounds may spend in a day, UTC (0026)."
    )

    @model_validator(mode="after")
    def _rival_may_train(self) -> "Picks":
        if self.rival.id in NEVER_TRAIN_ON:
            raise ValueError(f"{self.rival.id}'s answers may not train, so it can't be the rival")
        return self


class CycleConfig(Strict):
    budget: Budget
    run: RunTemplate
    evaluation: Evaluation
    onboarding: Onboarding
    picks: Picks

    @classmethod
    def from_toml(cls, path: Path) -> "CycleConfig":
        with path.open("rb") as file:
            return cls.model_validate(tomllib.load(file))


@dataclass(frozen=True)
class LanguagePlan:
    """The cycle's settings for one language: the shared ones, with its own on top."""

    config: CycleConfig
    language: Language

    @property
    def code(self) -> str:
        return self.language.code

    @property
    def training_from(self) -> datetime | None:
        return self.language.settings.training_from

    @property
    def min_new_votes(self) -> int:
        return self.language.settings.min_new_votes

    @property
    def monthly_usd(self) -> float:
        return self.language.settings.monthly_usd

    @property
    def name_prefix(self) -> str:
        own = self.language.settings.name_prefix
        return own or f"{self.config.run.name_prefix}-{self.code}"

    @property
    def description(self) -> str:
        source = languages.name(self.language.source or "")
        return self.config.run.description.format(source=source, target=self.language.name)

    @property
    def eval_set(self) -> str:
        return self.language.eval_set("devtest")

    @property
    def gate(self) -> GateConfig:
        settings = self.language.settings
        return GateConfig(
            min_judge_win_rate=settings.min_judge_win_rate,
            guard_set=self.language.eval_set("dev"),
            human_check=settings.human_check,
        )


def plan(config: CycleConfig, code: str) -> LanguagePlan:
    return LanguagePlan(config, languages.load().target(code))
