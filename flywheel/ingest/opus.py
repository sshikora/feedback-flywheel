"""Load human-translated parallel text from OPUS as training events.

Only corpora that passed the license and origin check are used, each listed in the
file of the language it translates into, such as configs/languages/ceb.toml for the
review in docs/decisions/0015. Each download is pinned by hash and read straight
from the zip, so nothing is extracted to disk. A corpus pair becomes an event with
a reference signal: one candidate, the human translation, which nobody voted on.
"""

import hashlib
import os
import re
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from flywheel import languages
from flywheel.schema import (
    Candidate,
    Consent,
    EventContext,
    FeedbackEvent,
    ReferenceSignal,
    TranslationInput,
)

# Wiki markup, HTML, placeholders and escapes. Interface strings carry them, and a
# model trained on them would learn to emit them.
_MARKUP = re.compile(r"<[^>]*>|\{\{|\}\}|\[\[|\]\]|''|\$\d|&\w+;|%[sd]|\\n")

_OPUS = "Distributed through OPUS (Tiedemann, 2012)."


@dataclass(frozen=True)
class Corpus:
    """A corpus for one language pair, pinned in that language's file."""

    name: str
    pair: tuple[str, str]
    """The two codes in OPUS's order, which is alphabetical."""
    opus_name: str
    version: str
    released: datetime
    sha256: str
    license: str
    attribution: str

    @property
    def url(self) -> str:
        return (
            f"https://object.pouta.csc.fi/OPUS-{self.opus_name}/{self.version}"
            f"/moses/{'-'.join(self.pair)}.txt.zip"
        )

    @property
    def archive_name(self) -> str:
        return f"{self.opus_name}-{self.version}.{'-'.join(self.pair)}.zip"


def corpora(tgt: str) -> dict[str, Corpus]:
    """The corpora reviewed for translating into `tgt`, from its language file."""
    language = languages.load().target(tgt)
    pair = tuple(sorted((language.source or "", tgt)))
    return {
        name: Corpus(
            name=name,
            pair=(pair[0], pair[1]),
            opus_name=spec.opus_name,
            version=spec.version,
            released=spec.released,
            sha256=spec.sha256,
            license=spec.license,
            attribution=f"{spec.attribution} {_OPUS}",
        )
        for name, spec in language.corpora.items()
    }


@dataclass(frozen=True)
class CorpusImport:
    events: list[FeedbackEvent]
    skipped: Counter[str]


def source_name(name: str) -> str:
    return f"opus-{name}"


def licenses(sources: dict[str, int], tgt: str) -> dict[str, dict[str, str]]:
    """License and attribution for every OPUS corpus into `tgt` among these event sources."""
    by_source = {source_name(name): spec for name, spec in corpora(tgt).items()}
    return {
        source: {"license": spec.license, "attribution": spec.attribution, "url": spec.url}
        for source, spec in sorted(by_source.items())
        if source in sources
    }


def corpus(name: str, tgt: str) -> Corpus:
    found = corpora(tgt)
    if name not in found:
        raise ValueError(f"unknown corpus {name!r} for {tgt}, expected one of {sorted(found)}")
    return found[name]


def fetch_archive(name: str, tgt: str, cache_dir: Path) -> Path:
    spec = corpus(name, tgt)
    archive = cache_dir / "opus" / spec.archive_name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_name(archive.name + ".part")
        with urllib.request.urlopen(spec.url, timeout=120) as response:
            partial.write_bytes(response.read())
        os.replace(partial, archive)
    _verify(archive, spec)
    return archive


def _verify(archive: Path, spec: Corpus) -> None:
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != spec.sha256:
        raise ValueError(f"{archive} has sha256 {digest}, expected {spec.sha256}")


def load_events(archive: Path, name: str, language: str, src: str | None = None) -> CorpusImport:
    """Pairs from a corpus pinned in `language`'s file: into it from its source language,
    or from `src` to the other side."""
    spec = corpus(name, language)
    src = src or languages.load().target(language).source or ""
    if src not in spec.pair:
        raise ValueError(f"{name} is pinned for {'-'.join(spec.pair)}, not from {src}")
    tgt = spec.pair[1] if src == spec.pair[0] else spec.pair[0]
    with zipfile.ZipFile(archive) as zipped:
        sources = _read_lines(zipped, spec, src)
        targets = _read_lines(zipped, spec, tgt)
    if len(sources) != len(targets):
        raise ValueError(f"misaligned {name}: {len(sources)} vs {len(targets)} lines")

    reference = f"human:{source_name(name)}"
    events: list[FeedbackEvent] = []
    skipped: Counter[str] = Counter()
    for index, (source, target) in enumerate(zip(sources, targets, strict=True)):
        source, target = source.strip(), target.strip()
        if not source or not target:
            skipped["empty"] += 1
            continue
        if _MARKUP.search(source) or _MARKUP.search(target):
            skipped["markup"] += 1
            continue
        events.append(
            FeedbackEvent(
                id=f"opus:{name}:{spec.version}:{src}-{tgt}:{index}",
                source=source_name(name),
                origin="human",
                created_at=spec.released,
                input=TranslationInput(text=source, src_lang=src, tgt_lang=tgt),
                candidates=[Candidate(label="reference", model_id=reference, output=target)],
                signal=ReferenceSignal(chosen=[reference]),
                context=EventContext(blind=True),
                consent=Consent(training=True, publish=True),
            )
        )
    return CorpusImport(events, skipped)


def _read_lines(zipped: zipfile.ZipFile, spec: Corpus, lang: str) -> list[str]:
    member = f"{spec.opus_name}.{'-'.join(spec.pair)}.{lang}"
    return zipped.read(member).decode("utf-8").splitlines()
