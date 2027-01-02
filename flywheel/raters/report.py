"""Where a language stands, as the cycle tells the rater app after each pass (0026 step 2).

The rater app never reads the cycle's data, and the cycle never writes the rater
app's volume, so the cycle sends this short report instead. Speakers see their own
rows in it and the language's progress toward its next version. Model ids are in it
for the operator, and never reach a speaker's page.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class Version(BaseModel):
    """A version that went live, numbered in the order they did."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int = Field(ge=1)
    model: str = Field(description="The registry's id. Shown to the operator only.")
    live_from: datetime
    live_until: datetime | None = None
    rows: dict[str, int] = Field(
        default_factory=dict, description="Training examples from each speaker's work."
    )


class LanguageReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    language: str = Field(pattern=r"^[a-z]{2,3}$")
    at: datetime
    stage: str = Field(description="The cycle's stage: idle, training, evaluating, …")
    counted: int | None = Field(description="New votes and picks toward the next run.")
    needed: int = Field(ge=1, description="How many start a run.")
    spent_month_usd: float = Field(ge=0, description="On this language this month.")
    cap_usd: float = Field(ge=0, description="This language's monthly cap.")
    shared_left_usd: float = Field(description="Left in the shared monthly budget.")
    versions: list[Version] = Field(default_factory=list)
    waiting: dict[str, int] = Field(
        default_factory=dict,
        description="Each speaker's rows cleared for training that no live version has yet.",
    )

    def live(self) -> Version | None:
        return next((v for v in reversed(self.versions) if v.live_until is None), None)
