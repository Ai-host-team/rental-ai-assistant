"""Четырёхклассовый классификатор срочности.

Признаки и векторизатор хранятся в сохранённом пайплайне. На инференсе
используются только поля, которые реально пришли в запросе: пустые история
и правила не заполняются.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import LinearSVC

from .contracts import GuestRequest, Prediction, ScoreKind

PRIORITY_LABELS = ('low', 'medium', 'high', 'critical')
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / 'artifacts' / 'priority'
MODEL_VERSION = '1.0.0'


def compose_parts(values: Iterable[str | None]) -> str:
    """Соединяет поля тем же разделителем, что и при обучении."""
    parts = []
    for value in values:
        if value is None:
            parts.append('')
        elif not isinstance(value, str):
            raise TypeError('Поле текста должно быть строкой или None')
        else:
            parts.append(value)
    return '\n'.join(parts)


def request_field(request: GuestRequest, name: str) -> str:
    """Возвращает поле запроса. Отсутствующее значение остаётся пустой строкой."""
    value = getattr(request, name)
    if value is None:
        return ''
    if not isinstance(value, str):
        raise TypeError(f'{name} must be a string or None')
    return value


def compose_request(request: GuestRequest, fields: Sequence[str]) -> str:
    """Собирает текст модели из заранее выбранных полей запроса."""
    if not isinstance(request, GuestRequest):
        raise TypeError('Ожидается GuestRequest')
    return compose_parts(request_field(request, name) for name in fields)


def predicted_scores(pipeline, texts, predicted) -> tuple[Sequence[float | None], ScoreKind | None]:
    """Оценка предсказанного класса: вероятность либо decision score, без смешивания."""
    predicted = np.asarray(predicted)
    classifier = pipeline.named_steps['clf']
    classes = list(classifier.classes_)
    index = {label: i for i, label in enumerate(classes)}
    if hasattr(classifier, 'predict_proba') and not isinstance(classifier, LinearSVC):
        probabilities = pipeline.predict_proba(texts)
        scores = [float(probabilities[i, index[label]]) for i, label in enumerate(predicted)]
        return scores, 'probability'
    if hasattr(pipeline, 'decision_function'):
        decision = np.asarray(pipeline.decision_function(texts), dtype=float)
        if decision.ndim == 1:
            positive = classes[1]
            scores = [
                float(decision[i] if label == positive else -decision[i])
                for i, label in enumerate(predicted)
            ]
        else:
            scores = [float(decision[i, index[label]]) for i, label in enumerate(predicted)]
        return scores, 'decision_function'
    return [None] * len(predicted), None


class PriorityClassifier:
    """Один четырёхклассовый пайплайн: своя векторизация и классификатор."""

    def __init__(self, pipeline, fields: Sequence[str], model_version: str = MODEL_VERSION):
        self.pipeline = pipeline
        self.fields = tuple(fields)
        self.model_version = model_version
        unknown = set(self.fields) - {
            'instruction', 'previous_dialogue', 'policy_context', 'property_type', 'guest_stage',
        }
        if unknown or 'instruction' not in self.fields:
            raise ValueError(f'Недопустимый набор полей: {self.fields}')

    def predict(self, request: GuestRequest) -> Prediction:
        return self.predict_batch([request])[0]

    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]:
        requests = list(requests)
        if any(not isinstance(request, GuestRequest) for request in requests):
            raise TypeError('Ожидаются объекты GuestRequest')
        if not requests:
            return []
        texts = [compose_request(request, self.fields) for request in requests]
        labels = [str(label) for label in self.pipeline.predict(texts)]
        if any(label not in PRIORITY_LABELS for label in labels):
            raise ValueError('Модель вернула метку вне low/medium/high/critical')
        scores, score_kind = predicted_scores(self.pipeline, texts, labels)
        return [
            Prediction(
                label=label,
                model_version=self.model_version,
                score=None if score is None else float(score),
                score_kind=None if score is None else score_kind,
            )
            for label, score in zip(labels, scores)
        ]


def save_bundle(directory: Path, bundle: dict, manifest: dict, metrics: dict) -> None:
    """Сохраняет пайплайн и описание. Пользовательский класс в joblib не записывается."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / 'model.joblib')
    (directory / 'labels.json').write_text(
        json.dumps(list(PRIORITY_LABELS), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (directory / 'metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    manifest = dict(manifest)
    manifest.setdefault('artifact_files', ['model.joblib', 'labels.json', 'metrics.json'])
    (directory / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


def load_model(artifact_dir: str | Path | None = None):
    """Загружает доверенный артефакт приоритета без обучения."""
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Манифест не найден: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if str(manifest.get('contract_version')) != '1' or manifest.get('task') != 'priority':
        raise ValueError(
            'Несовместимый артефакт приоритета: '
            f"contract_version={manifest.get('contract_version')!r}, task={manifest.get('task')!r}"
        )
    bundle = joblib.load(directory / 'model.joblib')
    version = manifest.get('model_version', MODEL_VERSION)
    kind = bundle.get('kind')
    if kind == 'four_class':
        return PriorityClassifier(bundle['pipeline'], bundle['fields'], version)
    if kind == 'two_stage':
        from .critical_detector import TwoStagePriorityClassifier

        return TwoStagePriorityClassifier(
            detector=bundle['detector'],
            rest=bundle['rest'],
            threshold=float(bundle['threshold']),
            fields=bundle['fields'],
            model_version=version,
        )
    raise TypeError('Файл model.joblib не является артефактом приоритета')
