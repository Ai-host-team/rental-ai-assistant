"""Экспериментальная маршрутизация по уже полученным предсказаниям.

Решение не выполняет действие: execution_status всегда not_executed.
Исходные метки моделей сюда не переписываются. Critical поднимает маршрут
до emergency_protocol даже если бинарная модель вернула 0.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .contracts import GuestRequest, Priority

ACTIONS = (
    'emergency_protocol',
    'urgent_handoff',
    'handoff_staff',
    'clarify',
    'forward_to_kb',
    'manual_review',
)


@dataclass(frozen=True)
class RoutingDecision:
    action: str
    reason: str
    execution_status: str = 'not_executed'
    safety_override: bool = False
    escalation_applied: int | None = None

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError(f'Неизвестное действие маршрута: {self.action}')
        if self.execution_status != 'not_executed':
            raise ValueError('Прототип не подтверждает выполнение действия')
        if self.escalation_applied not in (None, 0, 1):
            raise ValueError('escalation_applied должен быть 0, 1 или None')

    def as_dict(self) -> dict:
        return asdict(self)


def route(
    request: GuestRequest,
    *,
    priority: Priority | None,
    needs_escalation: int | None,
    failed: bool = False,
    threat: bool = False,
) -> RoutingDecision:
    """Выбирает рекомендуемое действие. threat — внешнее экспериментальное правило."""
    if not isinstance(request, GuestRequest):
        raise TypeError('Ожидается GuestRequest')
    if failed or priority is None or needs_escalation is None:
        return RoutingDecision('manual_review', 'model_error', escalation_applied=None)
    if priority not in ('low', 'medium', 'high', 'critical'):
        return RoutingDecision('manual_review', 'invalid_priority', escalation_applied=None)
    if needs_escalation not in (0, 1):
        return RoutingDecision('manual_review', 'invalid_escalation', escalation_applied=None)

    if priority == 'critical' or threat:
        return RoutingDecision(
            'emergency_protocol',
            'safety_override_critical' if priority == 'critical' else 'experimental_threat_rule',
            safety_override=True,
            escalation_applied=1,
        )
    if priority == 'high' and needs_escalation == 1:
        return RoutingDecision('urgent_handoff', 'model_escalation', escalation_applied=1)
    if needs_escalation == 1:
        return RoutingDecision('handoff_staff', 'model_escalation', escalation_applied=1)
    if not request.policy_context.strip():
        return RoutingDecision('clarify', 'missing_policy_context', escalation_applied=0)
    return RoutingDecision('forward_to_kb', 'policy_context_present', escalation_applied=0)
