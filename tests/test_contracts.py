from dataclasses import FrozenInstanceError, asdict

import pytest

from src.ml.contracts import Classifier, GuestRequest, Prediction


def test_request_preserves_original():
    r = GuestRequest('  НЕ работает!  ')
    assert r.instruction == '  НЕ работает!  '
    assert r.previous_dialogue == '' and r.property_type is None
    assert asdict(r)['language'] == 'ru'
    with pytest.raises(FrozenInstanceError):
        r.instruction = 'changed'


@pytest.mark.parametrize('kwargs', [
    {'instruction': ' '},
    {'instruction': 12},
    {'instruction': 'x', 'language': 'en'},
    {'instruction': 'x', 'property_type': 'hostel'},
    {'instruction': 'x', 'guest_stage': 'bad'},
    {'instruction': 'x', 'previous_dialogue': None},
    {'instruction': 'x', 'property_id': ''},
])
def test_invalid_request(kwargs):
    with pytest.raises((ValueError,TypeError)):
        GuestRequest(**kwargs)


@pytest.mark.parametrize('kwargs', [
    {'label': True},
    {'label': 2},
    {'label': ' '},
    {'score': 0.5},
    {'score_kind': 'probability'},
    {'score': 1.1, 'score_kind': 'probability'},
    {'score': float('nan'), 'score_kind': 'decision_function'},
])
def test_invalid_prediction(kwargs):
    with pytest.raises((ValueError,TypeError)):
        Prediction(**({'label':0,'model_version':'v1'} | kwargs))


def test_prediction_and_protocol():
    class Dummy:
        def predict(self, request):
            return Prediction('wifi_problem','v1',.8,'probability')
        def predict_batch(self, requests):
            return [self.predict(r) for r in requests]
    model = Dummy()
    r = GuestRequest('Wi-Fi не работает')
    assert isinstance(model,Classifier)
    assert model.predict_batch([r]) == [model.predict(r)]
    assert Prediction(1,'v1',-2.,'decision_function').score == -2
