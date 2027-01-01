"""Canonical records. Other languages get their types from the exported JSON Schema."""

from flywheel.schema.datasets import DpoPair, SftExample
from flywheel.schema.evals import HumanRating, JudgeVerdict, TranslationRecord
from flywheel.schema.events import (
    Candidate,
    Consent,
    CorrectionSignal,
    CuratedEvent,
    EvalSegment,
    EventContext,
    FeedbackEvent,
    PreferenceSignal,
    ReferenceSignal,
    SourceText,
    TeacherSignal,
    TranslationInput,
)
from flywheel.schema.registry import ModelRecord, Status, StatusChange

__all__ = [
    "Candidate",
    "Consent",
    "CorrectionSignal",
    "CuratedEvent",
    "DpoPair",
    "EvalSegment",
    "EventContext",
    "FeedbackEvent",
    "HumanRating",
    "JudgeVerdict",
    "ModelRecord",
    "PreferenceSignal",
    "ReferenceSignal",
    "SftExample",
    "SourceText",
    "Status",
    "StatusChange",
    "TeacherSignal",
    "TranslationInput",
    "TranslationRecord",
]
