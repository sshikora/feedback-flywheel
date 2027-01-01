"""Languages as config: one TOML file per language in configs/languages (decision 0025).

A source language, English, has a code, a name and a FLORES code. A target language
also has a status, the cycle's settings for it and any human-translated corpora
reviewed for it. Its file is read on top of default.toml, so a new language needs only
what makes it different. No language code appears in the Python.

Exactly one language is marked `first`: Cebuano, which owns the data from before
languages were config.
"""

import functools
import os
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["source", "onboarding", "live", "paused"]
HumanCheck = bool | Literal["after"]

ENV = "FLYWHEEL_LANGUAGES"
DEFAULTS = "default.toml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CycleSettings(_Strict):
    training_from: datetime | None = Field(
        default=None,
        description="When this language's votes may start to train. Without it, they may "
        "from an hour after its first version went live, the cutoff the app's privacy page "
        "gives every language but Cebuano.",
    )
    min_new_votes: int = Field(ge=1)
    monthly_usd: float = Field(gt=0, description="This language's cap inside the budget.")
    min_judge_win_rate: float = Field(gt=0.5, le=1)
    human_check: HumanCheck
    name_prefix: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.-]*$")

    @model_validator(mode="after")
    def _aware(self) -> "CycleSettings":
        if self.training_from is not None and self.training_from.tzinfo is None:
            raise ValueError("training_from needs a time zone")
        return self


class Corpus(_Strict):
    """A human-translated OPUS corpus that passed the license review for this language."""

    opus_name: str
    version: str
    released: datetime
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    license: str
    attribution: str


class Language(_Strict):
    code: str = Field(pattern=r"^[a-z]{2,3}$", description="The app's code.")
    name: str = Field(min_length=1, description="The name the app's prompt uses.")
    flores: str = Field(pattern=r"^[a-z]{3}_[A-Z][a-z]{3}$", description="FLORES-200's code.")
    status: Status
    first: bool = False
    source: str | None = Field(
        default=None, description="For a target: what it is translated from."
    )
    cycle: CycleSettings | None = None
    corpora: dict[str, Corpus] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _shape(self) -> "Language":
        if self.is_target and (self.source is None or self.cycle is None):
            raise ValueError(f"{self.code} is a target and needs a source and cycle settings")
        if not self.is_target and (self.first or self.cycle or self.corpora):
            raise ValueError(f"{self.code} is a source language, so it has no target settings")
        return self

    @property
    def is_target(self) -> bool:
        return self.status != "source"

    @property
    def pair(self) -> str:
        return f"{self.source}-{self.code}"

    def eval_set(self, split: str) -> str:
        """A FLORES-200 eval set into this language, named as `flywheel ingest flores` stores it."""
        return f"flores200-{split}-{self.pair}"

    @property
    def settings(self) -> CycleSettings:
        if self.cycle is None:
            raise ValueError(f"{self.code} is not a target language")
        return self.cycle


class Languages:
    def __init__(self, languages: list[Language]) -> None:
        self._by_code = {language.code: language for language in languages}
        if len(self._by_code) != len(languages):
            raise ValueError("two language files share a code")
        firsts = [language.code for language in languages if language.first]
        if len(firsts) != 1:
            raise ValueError(f"exactly one language must be marked first, found {firsts}")
        for language in self.targets():
            source = self._by_code.get(language.source or "")
            if source is None or source.is_target:
                raise ValueError(
                    f"{language.code}'s source {language.source} is not a source language"
                )

    def __contains__(self, code: object) -> bool:
        return code in self._by_code

    def get(self, code: str) -> Language:
        if code not in self._by_code:
            raise KeyError(f"no language file for {code!r}; add configs/languages/{code}.toml")
        return self._by_code[code]

    def name(self, code: str) -> str:
        return self.get(code).name

    def target(self, code: str) -> Language:
        language = self.get(code)
        if not language.is_target:
            raise ValueError(f"{code} is a source language, not a target")
        return language

    def targets(self, *statuses: Status) -> list[Language]:
        """Target languages in code order, with any of these statuses, or all of them."""
        return [
            language
            for code, language in sorted(self._by_code.items())
            if language.is_target and (not statuses or language.status in statuses)
        ]

    def first(self) -> Language:
        return next(language for language in self._by_code.values() if language.first)


def directory() -> Path:
    """$FLYWHEEL_LANGUAGES, else the repository's configs/languages, else the one under cwd."""
    if os.environ.get(ENV):
        return Path(os.environ[ENV])
    beside = Path(__file__).resolve().parent.parent / "configs" / "languages"
    return beside if beside.is_dir() else Path("configs") / "languages"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in over.items():
        merged[key] = (
            _merge(merged[key], value)
            if isinstance(value, dict) and isinstance(merged.get(key), dict)
            else value
        )
    return merged


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def _defaults(path: Path) -> dict[str, Any]:
    defaults_path = path / DEFAULTS
    if not defaults_path.exists():
        raise FileNotFoundError(f"{defaults_path} is missing")
    return _read(defaults_path)


def _language(raw: dict[str, Any], defaults: dict[str, Any]) -> Language:
    return Language.model_validate(raw if raw.get("status") == "source" else _merge(defaults, raw))


@functools.cache
def _load(path: Path) -> Languages:
    defaults = _defaults(path)
    found = []
    for file in sorted(path.glob("*.toml")):
        if file.name == DEFAULTS:
            continue
        language = _language(_read(file), defaults)
        if language.code != file.stem:
            raise ValueError(f"{file} holds {language.code}; name it {language.code}.toml")
        found.append(language)
    return Languages(found)


def parse(text: str, path: Path | None = None) -> Language:
    """A language file's text as it would load, on top of default.toml, without writing it."""
    return _language(tomllib.loads(text), _defaults((path or directory()).resolve()))


def reload() -> None:
    """Forget the files read so far, such as after adding one."""
    _load.cache_clear()


def load(path: Path | None = None) -> Languages:
    """Every language, read once per directory."""
    return _load((path or directory()).resolve())


def get(code: str) -> Language:
    return load().get(code)


def name(code: str) -> str:
    return load().name(code)
