"""The cycle's settings: what every language shares, from one checked-in TOML file,
and what differs by language, from configs/languages.

Each run the cycle starts gets its own run config, written from these before
training and hashed into the registry, so its gate is still set in advance.
"""

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import Field

from flywheel import languages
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


class CycleConfig(Strict):
    budget: Budget
    run: RunTemplate
    evaluation: Evaluation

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
