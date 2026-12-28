"""Model records and their history in SQLite.

History is append-only. Status moves only along allowed transitions, and every
move, including a hold that leaves the status unchanged, is written with its
evidence. The one exception is a rollback after a failed audit, which brings
back the version a failed one replaced. Each model translates into one language,
and at most one model per language is live. When a new version goes live as
challenger, the live version for the same language is retired in the same
transaction, and no other language's is touched.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flywheel.schema import ModelRecord, Status, StatusChange
from flywheel.schema.registry import LIVE

ALLOWED: dict[Status, frozenset[Status]] = {
    "candidate": frozenset({"challenger", "retired"}),
    "challenger": frozenset({"champion", "retired"}),
    "champion": frozenset({"retired"}),
    "retired": frozenset(),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    record TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL REFERENCES models(id),
    change TEXT NOT NULL
);
"""


class NeedsMigration(RuntimeError):
    """The registry holds models from before each record named its language."""


class Registry:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        if self.unlabeled():
            self._db.close()
            raise NeedsMigration(
                f"{path} has models with no language; run `flywheel migrate` first"
            )

    def unlabeled(self) -> list[str]:
        """Models registered before records named their language."""
        rows = self._db.execute(
            "SELECT id FROM models WHERE json_extract(record, '$.language') IS NULL ORDER BY id"
        )
        return [model_id for (model_id,) in rows]

    @classmethod
    def label(cls, path: Path, language: str) -> list[str]:
        """Give every model with no language this one, in one transaction. Returns their ids.

        For the migration in decision 0025: every model registered before it
        translates into the first language.
        """
        db = sqlite3.connect(path)
        try:
            with db:
                rows = db.execute(
                    "SELECT id, record FROM models "
                    "WHERE json_extract(record, '$.language') IS NULL ORDER BY id"
                ).fetchall()
                for model_id, raw in rows:
                    record = ModelRecord.model_validate(json.loads(raw) | {"language": language})
                    db.execute(
                        "UPDATE models SET record = ? WHERE id = ?",
                        (record.model_dump_json(), model_id),
                    )
        finally:
            db.close()
        return [model_id for model_id, _ in rows]

    def close(self) -> None:
        self._db.close()

    def register(self, record: ModelRecord) -> ModelRecord:
        if record.status != "candidate":
            raise ValueError("a new model starts as a candidate")
        with self._transaction():
            if self._row(record.id) is not None:
                raise ValueError(f"{record.id} is already registered")
            self._db.execute(
                "INSERT INTO models (id, record, status) VALUES (?, ?, ?)",
                (record.id, record.model_dump_json(), record.status),
            )
            self._log(record.id, None, "candidate", "registered", {})
        return record

    def get(self, model_id: str) -> ModelRecord:
        row = self._row(model_id)
        if row is None:
            raise KeyError(model_id)
        return ModelRecord.model_validate_json(row)

    def models(
        self, status: Status | None = None, language: str | None = None
    ) -> list[ModelRecord]:
        query = "SELECT record FROM models"
        rows = (
            self._db.execute(query + " WHERE status = ? ORDER BY id", (status,))
            if status
            else self._db.execute(query + " ORDER BY id")
        )
        found = [ModelRecord.model_validate_json(record) for (record,) in rows]
        return [m for m in found if language is None or m.language == language]

    def live(self, language: str) -> ModelRecord | None:
        """The language's version a new candidate must beat. None until one passes the gate."""
        live = [m for m in self.models(language=language) if m.status in LIVE]
        if len(live) > 1:
            raise RuntimeError(f"{language} has {len(live)} live versions: {[m.id for m in live]}")
        return live[0] if live else None

    def languages(self) -> list[str]:
        """Every language with a registered model."""
        return sorted({m.language for m in self.models()})

    def update(self, model_id: str, **fields: Any) -> ModelRecord:
        """Fill in what is known after registration, such as the eval report or the cost."""
        if "status" in fields or "id" in fields or "language" in fields:
            raise ValueError("id and language are fixed; status changes go through transition")
        record = self.get(model_id).model_copy(update=fields)
        ModelRecord.model_validate(record.model_dump())
        with self._transaction():
            self._db.execute(
                "UPDATE models SET record = ? WHERE id = ?", (record.model_dump_json(), model_id)
            )
        return record

    def transition(
        self, model_id: str, to: Status, reason: str, evidence: dict[str, Any]
    ) -> ModelRecord:
        record = self.get(model_id)
        if to not in ALLOWED[record.status]:
            raise ValueError(f"{model_id} cannot move from {record.status} to {to}")
        replaced = self.live(record.language) if to == "challenger" else None
        with self._transaction():
            if replaced is not None:
                self._set_status(replaced, "retired")
                self._log(replaced.id, replaced.status, "retired", f"replaced by {model_id}", {})
            self._set_status(record, to)
            self._log(model_id, record.status, to, reason, evidence)
        return self.get(model_id)

    def rollback(self, model_id: str, reason: str, evidence: dict[str, Any]) -> ModelRecord | None:
        """Retire the live version and bring back the one it replaced, in one transaction.

        The only move back to an earlier status, used when the audit after release
        fails. Returns the restored version, or None if this was the first one live.
        """
        record = self.get(model_id)
        if record.status not in LIVE:
            raise ValueError(f"{model_id} is {record.status}, not live")
        replaced = next(
            (
                change.model_id
                for change in reversed(self.history())
                if change.reason == f"replaced by {model_id}"
            ),
            None,
        )
        restored = self.get(replaced) if replaced is not None else None
        with self._transaction():
            self._set_status(record, "retired")
            self._log(model_id, record.status, "retired", reason, evidence)
            if restored is not None:
                self._set_status(restored, "challenger")
                self._log(
                    restored.id, "retired", "challenger", f"restored after {model_id}: {reason}", {}
                )
        return self.get(restored.id) if restored is not None else None

    def hold(self, model_id: str, reason: str, evidence: dict[str, Any]) -> None:
        """Record a decision that leaves the status as it is, such as a failed gate."""
        record = self.get(model_id)
        with self._transaction():
            self._log(model_id, record.status, record.status, reason, evidence)

    def history(self, model_id: str | None = None) -> list[StatusChange]:
        query = "SELECT change FROM history"
        rows = (
            self._db.execute(query + " WHERE model_id = ? ORDER BY seq", (model_id,))
            if model_id
            else self._db.execute(query + " ORDER BY seq")
        )
        return [StatusChange.model_validate_json(change) for (change,) in rows]

    def _row(self, model_id: str) -> str | None:
        row = self._db.execute("SELECT record FROM models WHERE id = ?", (model_id,)).fetchone()
        return row[0] if row else None

    def _set_status(self, record: ModelRecord, status: Status) -> None:
        updated = record.model_copy(update={"status": status})
        self._db.execute(
            "UPDATE models SET record = ?, status = ? WHERE id = ?",
            (updated.model_dump_json(), status, record.id),
        )

    def _log(
        self,
        model_id: str,
        from_status: Status | None,
        to_status: Status,
        reason: str,
        evidence: dict[str, Any],
    ) -> None:
        change = StatusChange(
            model_id=model_id,
            at=datetime.now(UTC),
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            evidence=json.loads(json.dumps(evidence)),
        )
        self._db.execute(
            "INSERT INTO history (model_id, change) VALUES (?, ?)",
            (model_id, change.model_dump_json()),
        )

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        try:
            yield
        except BaseException:
            self._db.rollback()
            raise
        self._db.commit()
