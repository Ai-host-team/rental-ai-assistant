"""Предобработка русскоязычных обращений гостей для ML-моделей.

Исторические режимы сохранены для воспроизводимости экспериментов.
Расширенные NLP-режимы включаются явно. Модели и словари не скачиваются
во время обработки запросов. Исходные данные не изменяются.
"""

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache

PREPROCESSING_VERSION = '1.1.1'

# Исторический список шаблонных фраз из scripts/text_normalization.py.
# Его изменение нарушит воспроизводимость предыдущих экспериментов.
_STOCK = [
    'Нужна ваша помощь',
    'Что для этого требуется',
    'Объясните порядок действий',
    'Поможете разобраться',
    'Расскажите, пожалуйста, подробнее',
    'Можно уточнить подробности',
    'Подскажите, где это можно сделать',
    'Как это оформить',
    'Что нужно сделать',
    'Куда лучше обратиться',
    'Где мне найти нужный раздел',
    'Можно подсказать, что делать дальше',
    'Что можете посоветовать',
    'К кому можно обратиться',
    'Как лучше поступить',
    'Сообщите, что делать дальше',
    'Хотелось бы понять порядок действий',
    'Подскажите, пожалуйста',
    'У нас есть небольшие особенности поездки',
    'Хотелось бы избежать повторения ситуации',
    'Мы планировали спокойное проживание',
    'Проверяем список доступных удобств',
    'В описании объекта эту информацию не нашли',
]

_LEAD = re.compile(
    r'^\s*(?:да что же это такое|ч[её]рт возьми|блин)\s*[,!:.–—-]+\s*',
    re.IGNORECASE,
)
_STOCK_RE = re.compile(
    r'(?<!\w)(?:' + '|'.join(re.escape(s) for s in _STOCK) + r')[.!?]+(?=\s|$)',
    re.IGNORECASE,
)
_WORD = re.compile(r'[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*')
_TOKEN = re.compile(r'\w+(?:-\w+)*', re.UNICODE)

# Ограниченный список стоп-слов: не удаляем отрицания, вопросы и время.
# Более агрессивная фильтрация может изменить смысл обращения гостя.
_STOP_WORDS = frozenset(
    ['и', 'а', 'но', 'или', 'да', 'я', 'мы', 'вы', 'он', 'она', 'они', 'оно', 'мне', 'нам', 'вам', 'ему', 'ей', 'им', 'мой', 'моя', 'мои', 'наш', 'ваша', 'ваш', 'это', 'этот', 'эта', 'эти', 'тот', 'та', 'те']
)
PROTECTED_WORDS = frozenset(
    ['не', 'ни', 'нет', 'нельзя', 'без', 'никогда', 'срочно', 'немедленно', 'сейчас', 'сегодня', 'завтра', 'вчера', 'снова', 'опять', 'уже', 'еще', 'ещё', 'только', 'очень', 'долго', 'быстро', 'до', 'после', 'когда', 'где', 'почему', 'как', 'сколько', 'ли']
)

# Расширенный список применяется только к новым NLP-режимам.
# Это эвристическая защита отдельных слов, а не гарантия сохранения смысла.
_NLP_PROTECTED = PROTECTED_WORDS | frozenset(
    ['никак', 'ничуть', 'нисколько', 'нельзя', 'невозможно', 'нельзя', 'бы', 'да', 'нет', 'едва', 'почти', 'крайне', 'прямо', 'сразу', 'сейчас', 'немедля', 'срочно', 'срочная', 'срочный', 'срочные']
)


def _check(text: str) -> str:
    """Проверяет тип текста, не подменяя ошибочные значения пустой строкой."""
    if not isinstance(text, str):
        raise TypeError('Текст должен быть строкой (str).')
    return text


def normalize_text(text: str, lowercase: bool = False) -> str:
    """Нормализует Unicode и пробелы; регистр меняет только по запросу."""
    text = unicodedata.normalize('NFKC', _check(text))
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower() if lowercase else text


def archive_normalize(text: str) -> str:
    """Воспроизводит историческую нормализацию для классификации намерений.

    Удаляет некоторые шаблонные фразы и маркеры эмоциональной окраски.
    Не рекомендуется как режим по умолчанию для эскалации и приоритета.
    """
    text = unicodedata.normalize('NFKC', _check(text))
    text = _LEAD.sub('', text)
    text = _STOCK_RE.sub('', text)
    return re.sub(r'\s+', ' ', text).strip(' ,;')


@lru_cache(maxsize=1)
def _morph():
    """Загружает морфологический анализатор один раз на процесс."""
    try:
        from pymorphy3 import MorphAnalyzer
    except ImportError as exc:
        raise ImportError(
            'Для лемматизации установите pymorphy3 и pymorphy3-dicts-ru: '
            'uv add pymorphy3 pymorphy3-dicts-ru'
        ) from exc
    return MorphAnalyzer()


@lru_cache(maxsize=50000)
def _lemma(word: str) -> str:
    """Кеширует наиболее вероятную словарную лемму без учёта контекста."""
    return _morph().parse(word)[0].normal_form


def lemmatize_text(text: str) -> str:
    """Лемматизирует русские слова с помощью pymorphy3.

    Исторический режим приводит весь текст к нижнему регистру, в том числе
    латинские слова. Цифры и знаки пунктуации не удаляются.
    """
    return _WORD.sub(
        lambda match: _lemma(match.group()),
        normalize_text(text, lowercase=True),
    )


def remove_stopwords(text: str, stop_words: Iterable[str] = _STOP_WORDS) -> str:
    """Удаляет выбранные стоп-слова, сохраняя защищённые слова и пунктуацию."""
    words = {word.lower() for word in stop_words} - PROTECTED_WORDS
    text = normalize_text(text, lowercase=True)
    return normalize_text(
        _TOKEN.sub(lambda match: '' if match.group() in words else match.group(), text)
    )


@lru_cache(maxsize=1)
def _spacy_tokenizer():
    """Создаёт русский токенизатор spaCy без предобученной модели."""
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(
            'Для токенизации установите spaCy: uv add "spacy>=3.8,<3.9"'
        ) from exc
    return spacy.blank('ru').tokenizer


def tokenize_text(text: str) -> list[str]:
    """Разбивает текст на токены с учётом правил русского языка.

    Не удаляет намеренно пунктуацию, числа, ссылки и регистр символов.
    Для использования в CountVectorizer или TfidfVectorizer необходимо
    указать tokenizer=tokenize_text и token_pattern=None.
    Сам векторизатор по умолчанию может приводить текст к нижнему регистру.
    """
    return [
        token.text
        for token in _spacy_tokenizer()(normalize_text(text))
        if not token.is_space
    ]


@lru_cache(maxsize=1)
def _stemmer():
    """Создаёт стеммер Snowball без загрузки словаря стоп-слов NLTK."""
    try:
        from nltk.stem import SnowballStemmer
    except ImportError as exc:
        raise ImportError(
            'Для стемминга установите NLTK: uv add "nltk>=3.9,<4"'
        ) from exc
    return SnowballStemmer('russian', ignore_stopwords=False)


@lru_cache(maxsize=50000)
def _stem(word: str) -> str:
    """Кеширует основу слова, чтобы не повторять одинаковые вычисления."""
    return _stemmer().stem(word)


def _transform_doc(doc, transform) -> str:
    """Заменяет подходящие токены по исходным символьным смещениям.

    Такой подход сохраняет пробелы и пунктуацию нормализованного текста,
    а также токены, которые не должны подвергаться преобразованию.
    """
    parts = []
    cursor = 0

    for token in doc:
        parts.append(doc.text[cursor:token.idx])
        word = token.text

        if (
            _WORD.fullmatch(word)
            and word.lower() not in _NLP_PROTECTED
            and not token.like_url
            and not token.like_email
        ):
            replacement = transform(token)

            # Если NLP-библиотека не вернула подходящую форму,
            # оставляем исходный токен вместо потери информации.
            if not replacement or not _WORD.fullmatch(replacement):
                replacement = word
        else:
            replacement = word

        parts.append(replacement)
        cursor = token.idx + len(word)

    parts.append(doc.text[cursor:])
    return ''.join(parts)


def stem_text(text: str) -> str:
    """Выделяет основы русских слов с помощью NLTK и токенизации spaCy.

    Стемы не обязаны быть полноценными словами. Метод предназначен прежде
    всего для экспериментов с классическими моделями и TF-IDF.
    """
    doc = _spacy_tokenizer()(normalize_text(text))
    return _transform_doc(doc, lambda token: _stem(token.text.lower()))


@lru_cache(maxsize=1)
def _spacy_morphology():
    """Загружает русскую модель spaCy для морфологии и лемматизации."""
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(
            'Для контекстной лемматизации установите spaCy: '
            'uv add "spacy>=3.8,<3.9"'
        ) from exc

    try:
        # Сохраняем tok2vec, morphologizer, attribute_ruler и lemmatizer.
        # Синтаксический анализ и NER для данного режима не нужны.
        nlp = spacy.load(
            'ru_core_news_sm',
            disable=['parser', 'ner', 'senter'],
        )
    except OSError as exc:
        raise RuntimeError(
            'Не установлена русскоязычная модель spaCy ru_core_news_sm. '
            'Добавьте её в дополнительные зависимости contextual-nlp '
            'и выполните uv sync --extra contextual-nlp.'
        ) from exc

    if not {'morphologizer', 'lemmatizer'}.issubset(nlp.pipe_names):
        raise RuntimeError(
            'Модель spaCy должна содержать компоненты '
            'морфологического анализа и лемматизации.'
        )
    return nlp


def _contextual_doc(doc) -> str:
    """Восстанавливает текст, подставляя леммы из обработанного документа."""
    return _transform_doc(doc, lambda token: token.lemma_.lower())


def contextual_lemmatize_text(text: str) -> str:
    """Лемматизирует текст с учётом контекстных морфологических признаков.

    Использует предобученную модель ru_core_news_sm. Не скачивает модель
    автоматически и не подменяет этот режим словарной лемматизацией.
    """
    normalized = normalize_text(text)
    if not normalized:
        return normalized
    return _contextual_doc(_spacy_morphology()(normalized))


# Единый реестр исключает расхождение допустимых режимов между
# обработкой отдельного текста и пакетной обработкой.
_METHODS = {
    'raw': _check,
    'minimal': normalize_text,
    'archive': archive_normalize,
    'lemma': lemmatize_text,
    'stopwords': remove_stopwords,
    'stem': stem_text,
    'spacy_lemma': contextual_lemmatize_text,
}
PREPROCESSING_MODES = tuple(_METHODS)


def _get_method(mode: str):
    """Проверяет режим и возвращает соответствующую функцию обработки."""
    if not isinstance(mode, str) or mode not in _METHODS:
        raise ValueError(
            f'Неизвестный режим предобработки: {mode!r}. '
            f'Допустимые режимы: {", ".join(PREPROCESSING_MODES)}.'
        )
    return _METHODS[mode]


def preprocess_text(text: str, mode: str = 'minimal') -> str:
    """Обрабатывает одно обращение выбранным методом.

    По умолчанию используется минимальная нормализация, не удаляющая
    слова, отрицания и пунктуацию.
    """
    return _get_method(mode)(text)


def preprocess_batch(texts: Iterable[str], mode: str = 'minimal') -> list[str]:
    """Обрабатывает коллекцию текстов, сохраняя порядок и число элементов.

    Принимает итерируемый объект со строками, например список или Series.
    Для spaCy используется пакетный инференс через nlp.pipe; экземпляр
    NLP-модели не сохраняется внутри sklearn Pipeline.
    """
    method = _get_method(mode)
    if isinstance(texts, (str, bytes)):
        raise TypeError('Ожидается коллекция текстов, а не одна строка или байты.')

    if mode == 'spacy_lemma':
        normalized = [normalize_text(text) for text in texts]
        if not any(normalized):
            return normalized

        # Пакетная обработка снижает накладные расходы нейросетевого анализа.
        # Один процесс исключает создание копий модели для каждого работника.
        return [
            _contextual_doc(doc)
            for doc in _spacy_morphology().pipe(
                normalized, batch_size=64, n_process=1
            )
        ]

    return [method(text) for text in texts]