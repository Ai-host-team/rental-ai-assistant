"""Общий контракт инференса (раздел 7 технического задания)."""
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol, runtime_checkable

PropertyType = Literal['hotel', 'apartment', 'guesthouse']
GuestStage = Literal['before', 'during', 'after']
Priority = Literal['low', 'medium', 'high', 'critical']
ScoreKind = Literal['probability', 'decision_function']


@dataclass(frozen=True)
class GuestRequest:
    instruction: str
    previous_dialogue: str = ''
    policy_context: str = ''
    property_type: PropertyType | None = None
    guest_stage: GuestStage | None = None
    property_id: str | None = None
    language: str = 'ru'

    def __post_init__(self):
        for name in ('instruction', 'previous_dialogue', 'policy_context', 'language'):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f'{name} must be a string')
        if not self.instruction.strip():
            raise ValueError('instruction must not be blank')
        for name, allowed in (
            ('property_type', ('hotel', 'apartment', 'guesthouse')),
            ('guest_stage', ('before', 'during', 'after')),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f'{name} must be a string or None')
            if value is not None and value not in allowed:
                raise ValueError(f'Invalid {name}: {value!r}')
        if self.property_id is not None:
            if not isinstance(self.property_id, str):
                raise TypeError('property_id must be a string or None')
            if not self.property_id.strip():
                raise ValueError('property_id must not be blank')
        if self.language != 'ru':
            raise ValueError('Only ru is supported')


@dataclass(frozen=True)
class Prediction:
    label: str | int
    model_version: str
    score: float | None = None
    score_kind: ScoreKind | None = None

    def __post_init__(self):
        if type(self.label) is int:
            if self.label not in (0, 1):
                raise ValueError('Integer labels must be 0 or 1')
        elif not isinstance(self.label, str):
            raise TypeError('label must be a Python str or int')
        elif not self.label.strip():
            raise ValueError('label must not be blank')
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError('model_version must be a nonblank string')
        if (self.score is None) != (self.score_kind is None):
            raise ValueError('score and score_kind must be supplied together')
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise TypeError('score must be a Python float or int')
            if not isfinite(self.score):
                raise ValueError('score must be finite')
            if self.score_kind not in ('probability', 'decision_function'):
                raise ValueError('Invalid score_kind')
            if self.score_kind == 'probability' and not 0 <= self.score <= 1:
                raise ValueError('Probability must be in [0, 1]')


@runtime_checkable
class Classifier(Protocol):
    def predict(self, request: GuestRequest) -> Prediction: ...
    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]: ...
