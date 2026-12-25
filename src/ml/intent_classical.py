"""Обучение и инференс классического ансамбля классификации намерений."""
import warnings
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .contracts import GuestRequest, Prediction
from .preprocessing import preprocess_batch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = ROOT / 'artifacts/intent_classical/model.joblib'
MODEL_VERSION = '1.0.0'
SEED = 42


def make_vector(mode='minimal', analyzer='word', ngram=(1, 2)):
    """Создаёт необученную ветку признаков в соответствии с этапом 3."""
    return Pipeline([
        ('preprocessing', FunctionTransformer(
            preprocess_batch, validate=False, kw_args={'mode': mode})),
        ('tfidf', TfidfVectorizer(analyzer=analyzer, ngram_range=ngram,
                                  min_df=2, sublinear_tf=True)),
    ])


def make_features(kind, word_mode='spacy_lemma', char_weight=2.0):
    """Строит словные и символьные признаки без изменения исходного текста."""
    if kind == 'char':
        return make_vector(analyzer='char', ngram=(2, 5))
    if kind == 'hybrid':
        return Pipeline([
            ('union', FeatureUnion([
                ('word', make_vector(word_mode)),
                ('char', make_vector(analyzer='char_wb', ngram=(3, 5))),
            ], transformer_weights={'word': 1.0, 'char': char_weight})),
            ('norm', Normalizer()),
        ])
    raise ValueError(f'Неизвестный набор признаков: {kind}')


def normalize_scores(scores):
    """Стандартизует оценки каждого обращения по классам, не по батчу."""
    scores = np.asarray(scores, dtype=float)
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-9)


class ClassicalIntentClassifier:
    """Ансамбль двух LinearSVC и Logistic Regression с равными весами.

    Гибридные признаки вычисляются один раз и используются двумя моделями.
    Оценки ансамбля не являются вероятностями. Поддерживается общий контракт
    GuestRequest/Prediction; контекст не используется в качестве признака.
    """

    def __init__(self, word_mode='spacy_lemma', model_version=MODEL_VERSION):
        self.word_mode = word_mode
        self.model_version = model_version

    def fit(self, texts, labels):
        """Обучает все компоненты только на переданной обучающей выборке."""
        self.is_fitted_ = False
        if isinstance(texts, (str, bytes)):
            raise TypeError('Ожидается коллекция обучающих текстов.')
        texts = list(texts)
        labels = np.asarray(labels)
        if not texts or len(texts) != len(labels):
            raise ValueError('Тексты и метки должны иметь одинаковую ненулевую длину.')
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Обучающие тексты должны быть непустыми строками.')
        self.classes_ = np.unique(labels)
        if len(self.classes_) < 3:
            raise ValueError('Ансамбль рассчитан на многоклассовую задачу (не менее 3 классов).')
        self.char_features_ = make_features('char', self.word_mode)
        self.hybrid_features_ = make_features('hybrid', self.word_mode)
        self.char_svc_ = LinearSVC(C=1.0, class_weight='balanced',
                                   random_state=SEED, max_iter=5000)
        self.hybrid_svc_ = LinearSVC(C=1.0, class_weight='balanced',
                                     random_state=SEED, max_iter=5000)
        self.hybrid_lr_ = LogisticRegression(C=16.0, class_weight='balanced',
                                             random_state=SEED, max_iter=2000)
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            char = self.char_features_.fit_transform(texts, labels)
            hybrid = self.hybrid_features_.fit_transform(texts, labels)
            self.char_svc_.fit(char, labels)
            self.hybrid_svc_.fit(hybrid, labels)
            self.hybrid_lr_.fit(hybrid, labels)
        for model in (self.char_svc_, self.hybrid_svc_, self.hybrid_lr_):
            if not np.array_equal(model.classes_, self.classes_):
                raise ValueError('Порядок классов компонентов ансамбля не совпадает.')
        self.is_fitted_ = True
        return self

    def decision_function(self, texts):
        """Возвращает матрицу стандартизованных оценок ансамбля."""
        if not getattr(self, 'is_fitted_', False):
            raise NotFittedError('Модель ещё не обучена.')
        if isinstance(texts, (str, bytes)):
            raise TypeError('Передайте коллекцию текстов, а не одну строку.')
        texts = list(texts)
        if not texts:
            return np.empty((0, len(self.classes_)))
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Тексты должны быть непустыми строками.')
        with threadpool_limits(limits=1):
            char = self.char_features_.transform(texts)
            hybrid = self.hybrid_features_.transform(texts)
            scores = (normalize_scores(self.char_svc_.decision_function(char))
                      + normalize_scores(self.hybrid_svc_.decision_function(hybrid))
                      + normalize_scores(self.hybrid_lr_.decision_function(hybrid))) / 3
        if not np.isfinite(scores).all():
            raise ValueError('Ансамбль вернул неконечную оценку.')
        return scores

    def predict_labels(self, texts):
        """Возвращает метки для исследовательской оценки качества."""
        return self.classes_[self.decision_function(texts).argmax(axis=1)]

    def predict_batch(self, requests: Sequence[GuestRequest]) -> list[Prediction]:
        """Обрабатывает запросы в исходном порядке согласно общему контракту."""
        requests = list(requests)
        if any(not isinstance(r, GuestRequest) for r in requests):
            raise TypeError('Ожидаются объекты GuestRequest.')
        scores = self.decision_function([r.instruction for r in requests])
        indices = scores.argmax(axis=1)
        return [Prediction(label=str(self.classes_[i]), model_version=self.model_version,
                           score=float(row[i]), score_kind='decision_function')
                for row, i in zip(scores, indices)]

    def predict(self, request: GuestRequest) -> Prediction:
        """Определяет намерение одного гостя."""
        return self.predict_batch([request])[0]

    def top_k(self, request: GuestRequest, k: int = 3) -> list[Prediction]:
        """Возвращает лучшие классы по оценке ансамбля, а не по вероятности."""
        if not isinstance(request, GuestRequest):
            raise TypeError('Ожидается объект GuestRequest.')
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError('Количество классов должно быть положительным целым числом.')
        scores = self.decision_function([request.instruction])[0]
        # Стабильная сортировка сохраняет порядок классов при равных оценках.
        indices = np.argsort(-scores, kind='stable')[:k]
        return [Prediction(label=str(self.classes_[i]), model_version=self.model_version,
                           score=float(scores[i]), score_kind='decision_function') for i in indices]


def load_model(path=DEFAULT_ARTIFACT) -> ClassicalIntentClassifier:
    """Загружает собственный доверенный артефакт без повторного обучения."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Модель не найдена: {path}. Сначала выполните скрипт обучения.')
    model = joblib.load(path)
    if not isinstance(model, ClassicalIntentClassifier):
        raise TypeError('Файл не содержит классический классификатор намерений.')
    if not getattr(model, 'is_fitted_', False):
        raise NotFittedError('Сохранённая модель не обучена.')
    return model


def interactive_predict(model: ClassicalIntentClassifier):
    """Запускает ручную проверку модели до ввода команды выхода."""
    print('Ручная проверка намерений. Для выхода введите «выход».')
    while True:
        try:
            text = input('\nВаш вопрос: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nПроверка завершена.')
            break
        if text.casefold() in {'выход', 'exit', 'quit'}:
            break
        if not text:
            print('Введите непустое обращение.')
            continue
        request = GuestRequest(instruction=text)
        start = perf_counter()
        top = model.top_k(request, k=3)
        elapsed = (perf_counter() - start) * 1000
        print(f'Предсказание: {top[0].label}')
        for i, prediction in enumerate(top, start=1):
            score_text = 'нет данных' if prediction.score is None else f'{prediction.score:.4f}'
            print(f'  {i}. {prediction.label:<30} оценка: {score_text}')
        if len(top) > 1:
            first_score, second_score = top[0].score, top[1].score
            if first_score is not None and second_score is not None:
                print(f'Разрыв между двумя лидерами: {first_score - second_score:.4f}')
        print(f'Время инференса: {elapsed:.2f} мс')
        print('Оценки не являются вероятностями. Классификатор не формирует ответ гостю.')
