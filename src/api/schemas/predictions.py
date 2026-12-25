"""Общий контракт для инференса и истории. Расширяет BASE 1."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.ml.contracts import GuestStage, Priority, PropertyType
from src.ml.decision_engine import RoutingDecision

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instruction: NonBlank = Field(examples=["Не работает Wi-Fi в номере"])
    previous_dialogue: str = ""
    policy_context: str = ""
    property_type: PropertyType | None = None
    guest_stage: GuestStage | None = None
    property_id: NonBlank | None = None
    language: Literal["ru"] = "ru"


class ModelVersions(BaseModel):
    intent: str
    escalation: str
    priority: str


class ForwardResponse(BaseModel):
    intent: str
    category: str
    needs_escalation: Literal[0, 1]
    priority: Priority
    model_versions: ModelVersions
    routing: RoutingDecision
    experimental_only: Literal[True]


class ServiceInfo(BaseModel):
    description: str
    models: list[str]


class HealthResponse(BaseModel):
    status: Literal["ready"]


class UnavailableResponse(BaseModel):
    detail: str


class ModelUnavailableResponse(UnavailableResponse):
    routing: RoutingDecision
