"""Маршрутизация прототипа и загрузка сохранённых моделей.

Проверки с подставными классификаторами подтверждают код маршрута, а не качество ML.
Доля верных контекстных пар фиксируется как есть и не подгоняется под единицу.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.contracts import GuestRequest, Prediction  # noqa: E402
from src.ml.decision_engine import route  # noqa: E402
from src.ml.priority import load_model  # noqa: E402
from src.ml.service import MLService, load_category_map  # noqa: E402

PRIORITY_DIR = ROOT / 'artifacts' / 'priority'


class Stub:
    def __init__(self, label, version='1.0.0'):
        self.label = label
        self.version = version

    def predict(self, request: GuestRequest) -> Prediction:
        return Prediction(self.label, self.version)

    def predict_batch(self, requests):
        return [self.predict(request) for request in requests]


class Broken:
    def predict(self, request):
        raise RuntimeError('модель недоступна')


def service(intent='wifi_problem', escalation=0, priority='low', threat=None):
    return MLService(
        Stub(intent, 'intent-test'),
        Stub(escalation, 'escalation-test'),
        Stub(priority, 'priority-test'),
        {'wifi_problem': 'MAINTENANCE', 'safety_incident': 'SAFETY'},
        threat_rule=threat,
    )


def test_category_dictionary_matches_training_labels():
    mapping = load_category_map(ROOT)
    assert len(mapping) == 61
    assert mapping['wifi_problem'] == 'MAINTENANCE'


def test_routing_table():
    request = GuestRequest(instruction='Нужна помощь', policy_context='Правила объекта известны.')
    no_policy = GuestRequest(instruction='Нужна помощь')
    assert route(no_policy, priority='critical', needs_escalation=0).action == 'emergency_protocol'
    assert route(request, priority='critical', needs_escalation=0).safety_override is True
    assert route(request, priority='critical', needs_escalation=0).escalation_applied == 1
    assert route(request, priority='high', needs_escalation=1).action == 'urgent_handoff'
    assert route(request, priority='medium', needs_escalation=1).action == 'handoff_staff'
    assert route(request, priority='low', needs_escalation=1).action == 'handoff_staff'
    assert route(no_policy, priority='low', needs_escalation=0).action == 'clarify'
    assert route(request, priority='low', needs_escalation=0).action == 'forward_to_kb'
    assert route(request, priority='low', needs_escalation=0, threat=True).action == 'emergency_protocol'
    failed = route(request, priority=None, needs_escalation=None, failed=True)
    assert failed.action == 'manual_review'
    assert failed.execution_status == 'not_executed'


def test_critical_override_keeps_model_escalation():
    result = service(priority='critical', escalation=0).predict(
        GuestRequest(instruction='В комнате дым'),
    )
    assert result['needs_escalation'] == 0
    assert result['priority'] == 'critical'
    assert result['routing']['action'] == 'emergency_protocol'
    assert result['routing']['reason'] == 'safety_override_critical'
    assert result['routing']['escalation_applied'] == 1
    assert result['routing']['execution_status'] == 'not_executed'
    assert result['predictions']['escalation']['label'] == 0
    assert result['experimental_only'] is True


def test_model_failure_does_not_claim_success():
    broken = MLService(Broken(), Stub(0), Stub('low'), {'wifi_problem': 'MAINTENANCE'})
    result = broken.predict(GuestRequest(instruction='Где фен?'))
    encoded = json.dumps(result, ensure_ascii=False)
    assert result['routing']['action'] == 'manual_review'
    assert result['routing']['execution_status'] == 'not_executed'
    assert result['intent'] is None
    assert 'executed' not in encoded.replace('not_executed', '')
    assert result['error']['type'] == 'RuntimeError'


def test_missing_context_is_not_invented():
    request = GuestRequest(instruction='Можно с собакой?')
    result = service(escalation=0, priority='low').predict(request)
    assert request.previous_dialogue == ''
    assert request.policy_context == ''
    assert result['routing']['action'] == 'clarify'
    assert result['routing']['reason'] == 'missing_policy_context'


def test_single_and_batch_match():
    model = service(escalation=1, priority='high')
    request = GuestRequest(instruction='Сломался замок', policy_context='Доступ через сотрудника.')
    assert model.predict_batch([request]) == [model.predict(request)]


def test_intent_models_are_interchangeable():
    request = GuestRequest(instruction='Не работает интернет', policy_context='Пароль в карточке.')
    classical = service(intent='wifi_problem', escalation=1, priority='medium').predict(request)
    semantic = service(intent='safety_incident', escalation=1, priority='medium').predict(request)
    assert classical['routing']['action'] == semantic['routing']['action'] == 'handoff_staff'
    assert classical['intent'] != semantic['intent']
    assert classical['category'] == 'MAINTENANCE'
    assert semantic['category'] == 'SAFETY'
    assert classical['priority'] == semantic['priority']


def _cli(args):
    return subprocess.run(
        [sys.executable, 'scripts/predict.py', *args],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


def test_blank_cli_is_validation_error():
    completed = _cli(['--instruction', '   '])
    assert completed.returncode == 2
    payload = json.loads(completed.stdout)
    assert payload['execution_status'] == 'not_executed'


def test_missing_intent_artifact_is_not_success():
    if (ROOT / 'artifacts/intent_classical/model.joblib').exists():
        pytest.skip('классический артефакт на месте, отказ загрузки здесь не проверяется')
    completed = _cli(['--instruction', 'Где парковка?'])
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload['execution_status'] == 'not_executed'
    assert 'ModelUnavailable' in payload['error']['type']


@pytest.mark.skipif(not (PRIORITY_DIR / 'model.joblib').exists(), reason='Нет артефакта priority')
def test_priority_loads_in_a_fresh_process():
    completed = subprocess.run(
        [sys.executable, '-c', 'from src.ml.priority import load_model; load_model()'],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.skipif(
    not (PRIORITY_DIR / 'model.joblib').exists()
    or not (ROOT / 'experiments/priority/contrast_pairs.json').exists(),
    reason='Нет результата по контекстным парам',
)
def test_contrast_pair_rate_is_recorded_without_changing_labels():
    saved = json.loads((ROOT / 'experiments/priority/contrast_pairs.json').read_text(encoding='utf-8'))
    frame = pd.read_csv(
        ROOT / 'data/evaluation/new_context_contrasts.csv',
        sep=';', encoding='utf-8-sig', dtype=str, keep_default_na=False,
    )
    model = load_model(PRIORITY_DIR)
    requests = [
        GuestRequest(
            instruction=row.instruction,
            previous_dialogue=row.previous_dialogue,
            policy_context=row.policy_context,
            property_type=row.property_type,
            guest_stage=row.guest_stage,
        )
        for row in frame.itertuples(index=False)
    ]
    predicted = [item.label for item in model.predict_batch(requests)]
    grouped = []
    work = frame.copy()
    work['predicted'] = predicted
    for _, part in work.groupby('instruction', sort=False):
        if len(part) == 2:
            grouped.append(part.priority.tolist() == part.predicted.tolist())
    rate = sum(grouped) / len(grouped)
    assert saved['n_pairs'] == 18
    assert len(grouped) == 18
    assert saved['pair_accuracy'] == pytest.approx(rate)
    assert 0.0 <= rate <= 1.0
