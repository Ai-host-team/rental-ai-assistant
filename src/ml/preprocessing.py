"""Pure text transformations. Do not overwrite original dataset columns."""
import re
import unicodedata
from functools import lru_cache
from typing import Iterable

# Exact list and regex from Refined/scripts/text_normalization.py.
_STOCK = ['Нужна ваша помощь','Что для этого требуется','Объясните порядок действий','Поможете разобраться','Расскажите, пожалуйста, подробнее','Можно уточнить подробности','Подскажите, где это можно сделать','Как это оформить','Что нужно сделать','Куда лучше обратиться','Где мне найти нужный раздел','Можно подсказать, что делать дальше','Что можете посоветовать','К кому можно обратиться','Как лучше поступить','Сообщите, что делать дальше','Хотелось бы понять порядок действий','Подскажите, пожалуйста','У нас есть небольшие особенности поездки','Хотелось бы избежать повторения ситуации','Мы планировали спокойное проживание','Проверяем список доступных удобств','В описании объекта эту информацию не нашли']
_LEAD = re.compile(r'^\s*(?:да что же это такое|ч[её]рт возьми|блин)\s*[,!:.–—-]+\s*', re.I)
_STOCK_RE = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(s) for s in _STOCK) + r')[.!?]+(?=\s|$)', re.I)
_WORD = re.compile(r'[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*')
_TOKEN = re.compile(r'\w+(?:-\w+)*', re.UNICODE)
# Deliberately small list; preserve question words, negation and time markers.
_STOP_WORDS = frozenset('и а но или да я мы вы он она они оно мне нам вам ему ей им мой моя мои наш ваша ваш это этот эта эти тот та те'.split())
PROTECTED_WORDS = frozenset('не ни нет нельзя без никогда срочно немедленно сейчас сегодня завтра вчера снова опять уже еще ещё только очень долго быстро до после когда где почему как сколько ли'.split())


def _check(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('text must be str')
    return text


def normalize_text(text: str, lowercase: bool = False) -> str:
    text = unicodedata.normalize('NFKC', _check(text))
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower() if lowercase else text


def archive_normalize(text: str) -> str:
    """Historical Intent baseline. Removes some tone markers: not default for triage."""
    t = unicodedata.normalize('NFKC', _check(text))
    t = _LEAD.sub('', t)
    t = _STOCK_RE.sub('', t)
    return re.sub(r'\s+', ' ', t).strip(' ,;')


@lru_cache(maxsize=1)
def _morph():
    try:
        from pymorphy3 import MorphAnalyzer
    except ImportError as exc:
        raise ImportError('Install pymorphy3 and pymorphy3-dicts-ru for lemmatization') from exc
    return MorphAnalyzer()


@lru_cache(maxsize=50000)
def _lemma(word: str) -> str:
    return _morph().parse(word)[0].normal_form


def lemmatize_text(text: str) -> str:
    """Lemmatize Russian tokens; preserve Latin words, digits and punctuation."""
    return _WORD.sub(lambda m: _lemma(m.group()), normalize_text(text, lowercase=True))


def remove_stopwords(text: str, stop_words: Iterable[str] = _STOP_WORDS) -> str:
    """Remove only selected full tokens, preserving negation/time words and punctuation."""
    words = {w.lower() for w in stop_words} - PROTECTED_WORDS
    t = normalize_text(text, lowercase=True)
    return normalize_text(_TOKEN.sub(lambda m: '' if m.group() in words else m.group(), t))


def preprocess_text(text: str, mode: str = 'minimal') -> str:
    methods = {'raw': _check, 'minimal': normalize_text, 'archive': archive_normalize,
               'lemma': lemmatize_text, 'stopwords': remove_stopwords}
    if mode not in methods:
        raise ValueError(f'Unknown preprocessing mode: {mode}')
    return methods[mode](text)


def preprocess_batch(texts: Iterable[str], mode: str = 'minimal') -> list[str]:
    if isinstance(texts, str):
        raise TypeError('Expected a collection of texts, not a single string')
    return [preprocess_text(t, mode) for t in texts]
