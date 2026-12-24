"""Контракт приоритета: метки, пакет, пустой контекст и повторная загрузка."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.contracts import GuestRequest  # noqa: E402
from src.ml.critical_detector import TwoStagePriorityClassifier  # noqa: E402
from src.ml.priority import (  # noqa: E402
    PRIORITY_LABELS,
    PriorityClassifier,
    compose_request,
    load_model,
    save_bundle,
)

ARTIFACT_DIR = ROOT / 'artifacts' / 'priority'


def toy_pipeline():
    texts = [
        'где полотенца', 'во сколько заезд',
        'хочу поздний выезд', 'можно ещё одну ночь',
        'нет горячей воды', 'кондиционер не холодит',
        'пожар на лестнице', 'нечем дышать в номере',
    ]
    labels = ['low', 'low', 'medium', 'medium', 'high', 'high', 'critical', 'critical']
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(alpha=1.0, max_iter=400, random_state=42)),
    ])
    pipeline.fit(texts, labels)
    return texts, pipeline


def test_compose_keeps_missing_context_empty():
    request = GuestRequest(instruction='Где парковка?')
    assert compose_request(request, ('instruction', 'policy_context')) == 'Где парковка?\n'
    assert request.policy_context == ''
    assert request.previous_dialogue == ''


def test_predict_contract_and_batch():
    _, pipeline = toy_pipeline()
    model = PriorityClassifier(pipeline, ('instruction',), 'test')
    requests = [
        GuestRequest(instruction='где полотенца'),
        GuestRequest(instruction='пожар на лестнице'),
    ]
    single = [model.predict(request) for request in requests]
    batch = model.predict_batch(requests)
    assert [item.label for item in single] == [item.label for item in batch]
    assert all(item.label in PRIORITY_LABELS for item in batch)
    assert all(item.score_kind == 'probability' for item in batch)
    assert model.predict_batch([]) == []


def test_blank_instruction_is_rejected():
    with pytest.raises(ValueError):
        GuestRequest(instruction='   ')


def test_save_and_load_roundtrip(tmp_path):
    _, pipeline = toy_pipeline()
    model = PriorityClassifier(pipeline, ('instruction',), 'test')
    save_bundle(
        tmp_path,
        {'kind': 'four_class', 'pipeline': pipeline, 'fields': ['instruction']},
        {
            'task': 'priority',
            'contract_version': '1',
            'model_version': 'test',
        },
        {'macro_f1_mean': 1.0},
    )
    loaded = load_model(tmp_path)
    request = GuestRequest(instruction='пожар на лестнице')
    assert loaded.predict(request) == model.predict(request)
    again = load_model(tmp_path)
    assert again.predict(request).label == loaded.predict(request).label


def test_incompatible_contract_is_rejected(tmp_path):
    joblib.dump({'kind': 'four_class'}, tmp_path / 'model.joblib')
    (tmp_path / 'manifest.json').write_text(json.dumps({
        'task': 'priority',
        'contract_version': '99',
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='Несовместимый'):
        load_model(tmp_path)


def test_two_stage_threshold_overrides_rest_model():
    texts = ['тихий вопрос', 'тихий вопрос два', 'пожар в доме', 'дым в коридоре']
    detector = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LinearSVC(class_weight='balanced', random_state=42)),
    ])
    detector.fit(texts, ['rest', 'rest', 'critical', 'critical'])
    rest = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(alpha=1.0, max_iter=400, random_state=42)),
    ])
    rest.fit(['тихий вопрос', 'позже выехать'], ['low', 'medium'])
    model = TwoStagePriorityClassifier(detector, rest, threshold=0.0, fields=('instruction',), model_version='test')
    requests = [GuestRequest(instruction=text) for text in ('тихий вопрос', 'пожар в доме')]
    model.threshold = 1e9
    assert all(item.label != 'critical' for item in model.predict_batch(requests))
    model.threshold = -1e9
    assert [item.label for item in model.predict_batch(requests)] == ['critical', 'critical']
    assert all(item.score_kind == 'decision_function' for item in model.predict_batch(requests))


@pytest.mark.skipif(not (ARTIFACT_DIR / 'model.joblib').exists(), reason='Сначала запустите scripts/train_priority.py')
def test_saved_artifact_predicts_allowed_priority():
    model = load_model(ARTIFACT_DIR)
    request = GuestRequest(instruction='Можно оставить чемодан до вечера, если выезд уже прошёл?')
    first = model.predict(request)
    second = load_model(ARTIFACT_DIR).predict(request)
    batch = model.predict_batch([request, GuestRequest(instruction='В подъезде дым и нечем дышать')])
    assert first.label in PRIORITY_LABELS
    assert first.label == second.label
    assert first.score == second.score
    assert batch[0].label == first.label
    assert all(item.label in PRIORITY_LABELS for item in batch)
