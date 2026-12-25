"""The cycle's settings, from one checked-in TOML file.

Each run the cycle starts gets its own run config, written from the template here
before training and hashed into the registry, so its gate is still set in advance.
"""

import tomllib
from datetime import datetime
from pathlib import Path

from pydantic import Field

from flywheel.train.config import GateConfig, Hyperparameters, Strict


class Trigger(Strict):
    min_new_votes: int = Field(
        ge=1, description="Votes cleared for training that the live model never learned from."
    )
    target_language: str = Field(min_length=2)


class Budget(Strict):
    monthly_usd: float = Field(gt=0, description="Everything the cycle spends in a month.")
    eval_usd: float = Field(
        gt=0, description="Set aside for evaluating each run: Modal, the judge and serving setup."
    )


class RunTemplate(Strict):
    name_prefix: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    description: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    base_weights: str = Field(pattern=r"^hf:.+$", description="For evaluating the first version.")
    seed: int
    max_cost_usd: float = Field(gt=0)
    hyperparameters: Hyperparameters
    gate: GateConfig


class Evaluation(Strict):
    eval_set: str
    judge_sentences: int = Field(ge=1)
    audit_sentences: int = Field(ge=10)
    max_cost_usd: float = Field(gt=0)


class CycleConfig(Strict):
    training_from: datetime | None = Field(
        default=None,
        description="When the app's privacy page began naming the training provider. "
        "Votes from then on may train; without it, none may.",
    )
    trigger: Trigger
    budget: Budget
    run: RunTemplate
    evaluation: Evaluation

    @classmethod
    def from_toml(cls, path: Path) -> "CycleConfig":
        with path.open("rb") as file:
            return cls.model_validate(tomllib.load(file))
