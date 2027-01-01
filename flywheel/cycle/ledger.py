"""What the cycle has spent, so a month's runs stay inside its budget.

One ledger covers every language, so the shared monthly budget is one sum. Each
entry names its language, so each language's cap is a sum too.
"""

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from flywheel.storage import append_jsonl, read_jsonl


class Spend(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: datetime
    run: str
    language: str = Field(pattern=r"^[a-z]{2,3}$")
    kind: str = Field(description="training, evaluation, or a new language's baseline or teacher")
    usd: float = Field(ge=0)


def record(
    path: Path, run: str, language: str, kind: str, usd: float, now: datetime | None = None
) -> None:
    entry = Spend(at=now or datetime.now(UTC), run=run, language=language, kind=kind, usd=usd)
    append_jsonl(path, [entry])


def spent_in_month(path: Path, now: datetime | None = None, language: str | None = None) -> float:
    """Spending since the first of this month, in UTC: on one language, or on all."""
    now = now or datetime.now(UTC)
    if not path.exists():
        return 0.0
    return sum(
        entry.usd
        for entry in read_jsonl(path, Spend)
        if (entry.at.year, entry.at.month) == (now.year, now.month)
        and (language is None or entry.language == language)
    )


def spent_today(path: Path, language: str, kind: str, now: datetime | None = None) -> float:
    """Spending of one kind on one language since midnight UTC."""
    now = now or datetime.now(UTC)
    if not path.exists():
        return 0.0
    return sum(
        entry.usd
        for entry in read_jsonl(path, Spend)
        if entry.at.date() == now.date() and entry.language == language and entry.kind == kind
    )
