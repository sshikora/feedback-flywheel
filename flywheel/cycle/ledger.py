"""What the cycle has spent, so a month's runs stay inside its budget."""

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from flywheel.storage import append_jsonl, read_jsonl


class Spend(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: datetime
    run: str
    kind: str = Field(description="training or evaluation")
    usd: float = Field(ge=0)


def record(path: Path, run: str, kind: str, usd: float, now: datetime | None = None) -> None:
    append_jsonl(path, [Spend(at=now or datetime.now(UTC), run=run, kind=kind, usd=usd)])


def spent_in_month(path: Path, now: datetime | None = None) -> float:
    """Spending since the first of this month, in UTC."""
    now = now or datetime.now(UTC)
    if not path.exists():
        return 0.0
    return sum(
        entry.usd
        for entry in read_jsonl(path, Spend)
        if (entry.at.year, entry.at.month) == (now.year, now.month)
    )
