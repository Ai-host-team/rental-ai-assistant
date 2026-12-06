"""Shared request and prediction contract from checkpoint 3, section 7."""

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

PropertyType = Literal["hotel", "apartment", "guesthouse"]
GuestStage = Literal["before", "during", "after"]
Priority = Literal["low", "medium", "high", "critical"]
ScoreKind = Literal["probability", "decision_function"]

PROPERTY_TYPES: frozenset[str] = frozenset({"hotel", "apartment", "guesthouse"})
GUEST_STAGES: frozenset[str] = frozenset({"before", "during", "after"})
PRIORITIES: tuple[Priority, ...] = ("low", "medium", "high", "critical")
SUPPORTED_LANGUAGES: frozenset[str] = frozenset({"ru"})


class ContractError(ValueError):
    """Invalid guest request or an unsupported field value."""


@dataclass(frozen=True)
class GuestRequest:
    instruction: str
    previous_dialogue: str = ""
    policy_context: str = ""
    property_type: PropertyType | None = None
    guest_stage: GuestStage | None = None
    property_id: str | None = None
    language: str = "ru"

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ContractError("instruction must be a non-empty string")
        if not isinstance(self.previous_dialogue, str):
            raise ContractError("previous_dialogue must be a string")
        if not isinstance(self.policy_context, str):
            raise ContractError("policy_context must be a string")
        if self.property_type is not None and self.property_type not in PROPERTY_TYPES:
            raise ContractError(f"unsupported property_type: {self.property_type}")
        if self.guest_stage is not None and self.guest_stage not in GUEST_STAGES:
            raise ContractError(f"unsupported guest_stage: {self.guest_stage}")
        if self.property_id is not None and not isinstance(self.property_id, str):
            raise ContractError("property_id must be a string or None")
        if not isinstance(self.language, str) or self.language not in SUPPORTED_LANGUAGES:
            raise ContractError(f"unsupported language: {self.language}")


@dataclass(frozen=True)
class Prediction:
    label: str | int
    model_version: str
    score: float | None = None
    score_kind: ScoreKind | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ContractError("model_version must be a non-empty string")
        if self.score is not None and not isinstance(self.score, (int, float)):
            raise ContractError("score must be a number or None")
        if (self.score is None) != (self.score_kind is None):
            raise ContractError("score and score_kind must be set together")
        if self.score_kind is not None and self.score_kind not in (
            "probability",
            "decision_function",
        ):
            raise ContractError(f"unsupported score_kind: {self.score_kind}")


class Classifier(Protocol):
    def predict(self, request: GuestRequest) -> Prediction: ...

    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]: ...
