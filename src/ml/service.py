"""Локальный прототип: три классификатора загружаются один раз и вызываются параллельно.

Модели не видят истинные метки друг друга. Ошибка любой модели останавливает
автоматическое действие и оставляет ручную обработку.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .contracts import GuestRequest, Prediction
from .datasets import INTENTS, ROOT, read_csv
from .decision_engine import route

logger = logging.getLogger(__name__)
CONFIG_PATH = ROOT / 'configs' / 'active_models.json'


class ModelUnavailable(RuntimeError):
    """Артефакт не найден или не загружается. Это не успешный ответ гостю."""


def load_category_map(root: Path = ROOT) -> dict[str, str]:
    """Строит единственное соответствие intent → category по фиксированным split-файлам."""
    frames = []
    for name in ('train', 'validation', 'test'):
        path = Path(root) / f'data/processed/intent_{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Нет словаря категорий: {path}')
        frames.append(read_csv(path)[['intent', 'category']])
    data = pd.concat(frames, ignore_index=True)
    mapping = {}
    for intent, categories in data.groupby('intent').category.unique().items():
        values = {str(item) for item in categories}
        if len(values) != 1:
            raise ValueError(f'У намерения {intent} несколько категорий: {sorted(values)}')
        mapping[str(intent)] = next(iter(values))
    missing = set(INTENTS) - set(mapping)
    if missing:
        raise ValueError(f'В словаре нет намерений: {sorted(missing)}')
    return mapping


def _prediction_payload(prediction: Prediction) -> dict:
    return {
        'label': prediction.label,
        'model_version': prediction.model_version,
        'score': prediction.score,
        'score_kind': prediction.score_kind,
    }


class MLService:
    """Держит активные модели и возвращает общий результат одного запроса."""

    def __init__(self, intent, escalation, priority, categories: dict[str, str], threat_rule=None):
        self.intent = intent
        self.escalation = escalation
        self.priority = priority
        self.categories = dict(categories)
        self.threat_rule = threat_rule or (lambda request: False)

    @classmethod
    def load(cls, config_path: str | Path | None = None, threat_rule=None) -> MLService:
        path = Path(config_path) if config_path is not None else CONFIG_PATH
        config = json.loads(path.read_text(encoding='utf-8'))
        root = path.resolve().parents[1]
        artifacts = config['artifacts']

        def location(name: str) -> Path:
            target = Path(artifacts[name])
            return target if target.is_absolute() else root / target

        intent_name = config['intent']
        try:
            intent = _load_named(intent_name, location(intent_name))
            escalation = _load_named(config['escalation'], location(config['escalation']))
            priority = _load_named(config['priority'], location(config['priority']))
            categories = load_category_map(root)
        except Exception as exc:
            raise ModelUnavailable(
                'Не удалось загрузить активные модели. Автоматическое действие не выполняется. '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        return cls(intent, escalation, priority, categories, threat_rule)

    def predict(self, request: GuestRequest) -> dict:
        if not isinstance(request, GuestRequest):
            raise TypeError('Ожидается GuestRequest')
        try:
            intent_prediction = self.intent.predict(request)
            escalation_prediction = self.escalation.predict(request)
            priority_prediction = self.priority.predict(request)
            self._check(intent_prediction, escalation_prediction, priority_prediction)
        except Exception as exc:
            logger.exception('Сбой классификации обращения, требуется ручная проверка')
            return self._failed(request, exc)
        return self._success(request, intent_prediction, escalation_prediction, priority_prediction)

    def predict_batch(self, requests) -> list[dict]:
        requests = list(requests)
        if any(not isinstance(request, GuestRequest) for request in requests):
            raise TypeError('Ожидаются объекты GuestRequest')
        return [self.predict(request) for request in requests]

    def _check(self, intent_prediction, escalation_prediction, priority_prediction):
        if type(intent_prediction.label) is not str or intent_prediction.label not in self.categories:
            raise ValueError('Намерение вне словаря категорий')
        if type(escalation_prediction.label) is not int or escalation_prediction.label not in (0, 1):
            raise ValueError('Эскалация должна быть целым 0 или 1')
        if priority_prediction.label not in ('low', 'medium', 'high', 'critical'):
            raise ValueError('Недопустимый приоритет')

    def _success(self, request, intent_prediction, escalation_prediction, priority_prediction) -> dict:
        priority = priority_prediction.label
        escalation = escalation_prediction.label
        threat = bool(self.threat_rule(request))
        decision = route(
            request,
            priority=priority,
            needs_escalation=escalation,
            threat=threat,
        )
        return {
            'intent': intent_prediction.label,
            'category': self.categories[intent_prediction.label],
            'needs_escalation': escalation,
            'priority': priority,
            'model_versions': {
                'intent': intent_prediction.model_version,
                'escalation': escalation_prediction.model_version,
                'priority': priority_prediction.model_version,
            },
            'predictions': {
                'intent': _prediction_payload(intent_prediction),
                'escalation': _prediction_payload(escalation_prediction),
                'priority': _prediction_payload(priority_prediction),
            },
            'routing': decision.as_dict(),
            'experimental_only': True,
        }

    def _failed(self, request: GuestRequest, exc: Exception) -> dict:
        decision = route(request, priority=None, needs_escalation=None, failed=True)
        return {
            'intent': None,
            'category': None,
            'needs_escalation': None,
            'priority': None,
            'model_versions': {},
            'predictions': {},
            'routing': decision.as_dict(),
            'error': {'type': type(exc).__name__, 'message': str(exc)},
            'experimental_only': True,
        }


def _load_named(name: str, path: Path):
    if name == 'intent_classical':
        from . import intent_classical

        return intent_classical.load_model(path)
    if name == 'intent_semantic':
        from . import intent_semantic

        return intent_semantic.load_model(path)
    if name == 'escalation':
        from . import escalation

        return escalation.load_model(path)
    if name == 'priority':
        from . import priority

        return priority.load_model(path)
    raise ValueError(f'Неизвестный компонент: {name}')
