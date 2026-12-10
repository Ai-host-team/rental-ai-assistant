"""Обучение приоритета и сохранение артефакта.

Запуск из корня репозитория:
    python scripts/train_priority.py

Групповые фолды берутся из qa/group_cv_manifest.csv и не перемешиваются заново.
Валидационные сценарные группы в эти фолды не входят. Модель выбирается по средней
Macro F1 на фолдах исходного ядра. Стресс-тест считается после выбора и на выбор не влияет.

Заполненные previous_dialogue и policy_context в Refined содержат шаблон решения
(«экстренный протокол» почти только у critical). Такой текст held-out фолда
не участвует в выборе модели. Для сравнения curated/full с Safety Core
у строк исходного ядра восстанавливаются входы qa/original_triage_train.csv.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.contracts import GuestRequest  # noqa: E402
from src.ml.critical_detector import critical_decision_scores  # noqa: E402
from src.ml.datasets import load_splits, read_csv  # noqa: E402
from src.ml.priority import (  # noqa: E402
    MODEL_VERSION,
    PRIORITY_LABELS,
    compose_parts,
    save_bundle,
)

ARTIFACT_DIR = ROOT / 'artifacts' / 'priority'
EXPERIMENT_DIR = ROOT / 'experiments' / 'priority'
RANDOM_SEED = 42
LABELS = list(PRIORITY_LABELS)
TEXT_COLUMNS = [
    'instruction', 'property_type', 'guest_stage', 'previous_dialogue', 'policy_context',
]
FIELD_SETS = {
    'instruction': ('instruction',),
    'dialogue': ('previous_dialogue',),
    'policy': ('policy_context',),
    'context': ('property_type', 'guest_stage', 'previous_dialogue', 'policy_context'),
    'instruction_dialogue': ('instruction', 'previous_dialogue'),
    'instruction_policy': ('instruction', 'policy_context'),
    'instruction_meta': ('instruction', 'property_type', 'guest_stage'),
    'instruction_context': (
        'instruction', 'property_type', 'guest_stage', 'previous_dialogue', 'policy_context',
    ),
}
LEAKY_FIELDS = {'previous_dialogue', 'policy_context'}
FILLED_DATASETS = {'curated_filled', 'full_filled'}
PUBLISHED = {
    'safety_core_group_cv_macro_f1': 0.8352,
    'safety_core_stress_macro_f1': 0.9357,
    'safety_core_stress_recall_critical': '21/22',
    'curated_group_cv_macro_f1': 0.8321,
    'curated_stress_macro_f1': 0.9434,
    'curated_stress_recall_critical': '22/22',
    'stress_recall_high': '20/21',
}


@dataclass(frozen=True)
class Spec:
    algorithm: str
    fields: tuple
    field_set: str
    ngram: tuple = (1, 2)
    analyzer: str = 'word'
    min_df: int = 2
    sublinear_tf: bool = True
    C: float = 1.0
    class_weight: str = 'balanced'
    knn_k: int = 15
    knn_weights: str = 'distance'
    oversample: bool = False

    def key(self, dataset: str, stage: str) -> tuple:
        return (
            stage, dataset, self.algorithm, self.field_set, self.ngram, self.analyzer,
            self.min_df, self.sublinear_tf, self.C, self.class_weight,
            self.knn_k, self.knn_weights, self.oversample,
        )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''


def class_weight_of(scheme: str, labels):
    if scheme in (None, 'none'):
        return None
    if scheme == 'balanced':
        return 'balanced'
    multiplier = {'critical_x2': 2.0, 'critical_x4': 4.0}[scheme]
    values, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    weights = {
        str(label): total / (len(values) * int(count))
        for label, count in zip(values, counts)
    }
    if 'critical' in weights:
        weights['critical'] *= multiplier
    return weights


def oversample(texts, labels, seed=RANDOM_SEED):
    """Дублирует классы только внутри уже отделённой обучающей части фолда."""
    texts = np.asarray(texts)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    counts = {label: int((labels == label).sum()) for label in np.unique(labels)}
    target = max(counts.values())
    chosen = []
    for label, count in counts.items():
        pool = np.flatnonzero(labels == label)
        extra = rng.choice(pool, size=target - count, replace=True) if count < target else np.array([], dtype=int)
        chosen.append(np.concatenate([pool, extra]))
    take = np.concatenate(chosen)
    rng.shuffle(take)
    return texts[take], labels[take]


def build_pipeline(spec: Spec, labels) -> Pipeline:
    vectorizer = TfidfVectorizer(
        analyzer=spec.analyzer,
        ngram_range=tuple(spec.ngram),
        min_df=spec.min_df,
        sublinear_tf=spec.sublinear_tf,
    )
    weight = class_weight_of(spec.class_weight, labels)
    if spec.algorithm == 'dummy':
        classifier = DummyClassifier(strategy='most_frequent')
    elif spec.algorithm == 'knn':
        classifier = KNeighborsClassifier(
            n_neighbors=spec.knn_k, weights=spec.knn_weights, metric='cosine',
        )
        return Pipeline([
            ('tfidf', vectorizer),
            ('svd', TruncatedSVD(n_components=100, random_state=RANDOM_SEED)),
            ('norm', Normalizer()),
            ('clf', classifier),
        ])
    elif spec.algorithm == 'logreg':
        classifier = LogisticRegression(
            alpha=1.0 / spec.C, class_weight=weight, max_iter=2000, random_state=RANDOM_SEED,
        )
    elif spec.algorithm == 'svc':
        classifier = LinearSVC(
            C=spec.C, class_weight=weight, random_state=RANDOM_SEED, max_iter=5000,
        )
    else:
        raise ValueError(spec.algorithm)
    return Pipeline([('tfidf', vectorizer), ('clf', classifier)])


def fit_pipeline(spec: Spec, texts, labels):
    if spec.oversample:
        texts, labels = oversample(texts, labels)
    model = build_pipeline(spec, labels)
    model.fit(texts, labels)
    return model


def priority_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    critical = y_true == 'critical'
    predicted_critical = y_pred == 'critical'
    precision = float(precision_score(
        y_true, y_pred, labels=['critical'], average='macro', zero_division=0,
    ))
    return {
        'macro_f1': float(f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, labels=LABELS, average='weighted', zero_division=0)),
        'accuracy': float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        'recall_high': float(recall_score(y_true, y_pred, labels=['high'], average='macro', zero_division=0)),
        'recall_critical': float(recall_score(
            y_true, y_pred, labels=['critical'], average='macro', zero_division=0,
        )),
        'precision_critical': precision,
        'critical_to_low_or_medium': int((critical & np.isin(y_pred, ['low', 'medium'])).sum()),
        'critical_predicted': int(predicted_critical.sum()),
        'n_critical': int(critical.sum()),
        'n': int(len(y_true)),
    }


def texts_for(frame: pd.DataFrame, fields: tuple) -> np.ndarray:
    columns = [frame[name].fillna('').astype(str) for name in fields]
    return np.array([compose_parts(values) for values in zip(*columns)], dtype=object)


def attach_original_core(frame: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """Подменяет входы строк ядра историческими, добавленные строки не трогает."""
    result = frame.copy()
    source = original.set_index('request_id')
    for column in TEXT_COLUMNS:
        mapped = result.request_id.map(source[column])
        result[column] = mapped.where(mapped.notna(), result[column]).fillna('').astype(str)
    return result


def load_frames() -> dict[str, pd.DataFrame]:
    folds = read_csv(ROOT / 'qa/group_cv_manifest.csv')
    folds = folds.loc[folds.task == 'priority', ['request_id', 'fold', 'group_id']]
    if folds.request_id.duplicated().any() or folds.groupby('group_id').fold.nunique().gt(1).any():
        raise SystemExit('Манифест групповой CV неоднозначен')
    manifest = read_csv(ROOT / 'qa/split_manifest.csv')
    validation_groups = set(manifest.loc[
        (manifest.task == 'triage') & (manifest.split == 'validation'), 'group_id',
    ])
    if set(folds.group_id) & validation_groups:
        raise SystemExit('Валидационные группы попали в обучающие фолды')

    original = read_csv(ROOT / 'qa/original_triage_train.csv')
    curated = load_splits('priority')['train']
    full = load_splits('priority', variant='full')['train']
    if set(original.request_id) - set(folds.request_id):
        raise SystemExit('У строк Safety Core нет фолда в qa/group_cv_manifest.csv')

    def with_folds(frame: pd.DataFrame) -> pd.DataFrame:
        merged = frame.merge(folds[['request_id', 'fold']], on='request_id', how='left')
        merged['fold'] = merged['fold'].fillna('-1').astype(int)
        return merged.reset_index(drop=True)

    return {
        'safety_core': with_folds(original),
        'curated_filled': with_folds(curated),
        'full_filled': with_folds(full),
        'curated_original_core': with_folds(attach_original_core(curated, original)),
        'full_original_core': with_folds(attach_original_core(full, original)),
    }


def eligible(dataset: str, fields: tuple) -> bool:
    """Held-out текст с реконструированным шаблоном правил не выбирает модель."""
    if dataset in FILLED_DATASETS and LEAKY_FIELDS.intersection(fields):
        return False
    return True


def cross_validate(frame: pd.DataFrame, texts: np.ndarray, spec: Spec):
    labels = frame.priority.to_numpy()
    fold = frame.fold.to_numpy()
    oof = np.empty(len(frame), dtype=object)
    per_fold = []
    started = perf_counter()
    for held_out in (0, 1, 2):
        test = fold == held_out
        train = ~test
        if test.sum() == 0 or len(np.unique(labels[train])) < 2:
            raise RuntimeError(f'Пустой или вырожденный фолд {held_out}')
        model = fit_pipeline(spec, texts[train], labels[train])
        predicted = np.asarray(model.predict(texts[test]), dtype=object)
        oof[test] = predicted
        per_fold.append(priority_metrics(labels[test], predicted))
    oof[fold < 0] = ''
    summary = aggregate(per_fold)
    summary['fit_seconds'] = round(perf_counter() - started, 3)
    return summary, oof


def aggregate(per_fold: list[dict]) -> dict:
    def column(name):
        return np.array([item[name] for item in per_fold], dtype=float)

    macro = column('macro_f1')
    critical = column('recall_critical')
    return {
        'macro_f1_mean': float(macro.mean()),
        'macro_f1_std': float(macro.std()),
        'macro_f1_min': float(macro.min()),
        'recall_high_mean': float(column('recall_high').mean()),
        'recall_high_min': float(column('recall_high').min()),
        'recall_critical_mean': float(critical.mean()),
        'recall_critical_std': float(critical.std()),
        'recall_critical_min': float(critical.min()),
        'precision_critical_mean': float(column('precision_critical').mean()),
        'dangerous_downgrades': int(column('critical_to_low_or_medium').sum()),
        'per_fold_macro_f1': [float(item) for item in macro],
        'per_fold_recall_critical': [float(item) for item in critical],
    }


def best_threshold(labels, scores, rest_labels) -> float:
    candidates = np.unique(np.concatenate([
        np.quantile(scores, np.linspace(0, 1, 41)),
        np.array([0.0]),
    ]))
    best_value, chosen = -1.0, 0.0
    for threshold in candidates:
        predicted = np.where(scores >= threshold, 'critical', rest_labels)
        value = priority_metrics(labels, predicted)['macro_f1']
        if value > best_value:
            best_value, chosen = value, float(threshold)
    return chosen


def cross_validate_two_stage(frame: pd.DataFrame, texts: np.ndarray, rest_spec: Spec):
    """Порог фолда выбирается по двум другим фолдам, не по его собственному OOF."""
    labels = frame.priority.to_numpy()
    fold = frame.fold.to_numpy()
    detector_spec = Spec(
        algorithm='svc', fields=rest_spec.fields, field_set=rest_spec.field_set,
        ngram=rest_spec.ngram, analyzer=rest_spec.analyzer, min_df=rest_spec.min_df,
        sublinear_tf=rest_spec.sublinear_tf, C=1.0, class_weight='balanced',
    )
    scores = np.full(len(frame), np.nan)
    rest = np.empty(len(frame), dtype=object)
    started = perf_counter()
    for held_out in (0, 1, 2):
        test = fold == held_out
        train = ~test
        detector = fit_pipeline(detector_spec, texts[train], np.where(labels[train] == 'critical', 'critical', 'rest'))
        scores[test] = critical_decision_scores(detector, texts[test])
        rest_rows = train & (labels != 'critical')
        rest_model = fit_pipeline(rest_spec, texts[rest_rows], labels[rest_rows])
        rest[test] = np.asarray(rest_model.predict(texts[test]), dtype=object)
    per_fold = []
    chosen = []
    oof = np.empty(len(frame), dtype=object)
    for held_out in (0, 1, 2):
        test = fold == held_out
        tune = (fold >= 0) & (fold != held_out)
        threshold = best_threshold(labels[tune], scores[tune], rest[tune])
        chosen.append(threshold)
        predicted = np.where(scores[test] >= threshold, 'critical', rest[test])
        oof[test] = predicted
        per_fold.append(priority_metrics(labels[test], predicted))
    oof[fold < 0] = ''
    summary = aggregate(per_fold)
    summary['fit_seconds'] = round(perf_counter() - started, 3)
    summary['thresholds'] = chosen
    summary['threshold'] = float(np.median(chosen))
    return summary, oof, detector_spec


def row_from(stage: str, dataset: str, spec: Spec, summary: dict, extra: dict | None = None) -> dict:
    fields = tuple(spec.fields)
    record = {
        'stage': stage,
        'dataset': dataset,
        'eligible': eligible(dataset, fields),
        'algorithm': spec.algorithm,
        'field_set': spec.field_set,
        'fields': list(fields),
        'ngram': list(spec.ngram),
        'analyzer': spec.analyzer,
        'min_df': spec.min_df,
        'sublinear_tf': spec.sublinear_tf,
        'C': spec.C,
        'class_weight': spec.class_weight,
        'knn_k': spec.knn_k,
        'knn_weights': spec.knn_weights,
        'oversample': spec.oversample,
        **{key: value for key, value in summary.items() if key not in {'per_fold_macro_f1', 'per_fold_recall_critical', 'thresholds'}},
        'per_fold_macro_f1': summary.get('per_fold_macro_f1'),
        'per_fold_recall_critical': summary.get('per_fold_recall_critical'),
    }
    if extra:
        record.update(extra)
    return record


def better(candidate: dict, incumbent: dict | None) -> bool:
    if incumbent is None:
        return True
    keys = (
        ('macro_f1_mean', False),
        ('recall_critical_mean', False),
        ('dangerous_downgrades', True),
        ('macro_f1_min', False),
    )
    for key, reverse in keys:
        left, right = candidate[key], incumbent[key]
        if left == right:
            continue
        return left < right if reverse else left > right
    order = {'safety_core': 0, 'curated_original_core': 1, 'full_original_core': 2}
    return order.get(candidate['dataset'], 9) < order.get(incumbent['dataset'], 9)


def optional_token(value, allowed):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text not in allowed:
        raise ValueError(f'Недопустимое значение {text!r}')
    return text


def requests_from_frame(frame: pd.DataFrame) -> list[GuestRequest]:
    """Пустые метаданные остаются пустыми и не заменяются содержимым другой строки."""
    requests = []
    for row in frame.itertuples(index=False):
        requests.append(GuestRequest(
            instruction=str(row.instruction),
            previous_dialogue='' if pd.isna(row.previous_dialogue) else str(row.previous_dialogue),
            policy_context='' if pd.isna(row.policy_context) else str(row.policy_context),
            property_type=optional_token(row.property_type, {'hotel', 'apartment', 'guesthouse'}),
            guest_stage=optional_token(row.guest_stage, {'before', 'during', 'after'}),
        ))
    return requests


def external_report(model, frame: pd.DataFrame, fields: tuple) -> dict:
    del fields
    predicted = np.asarray([item.label for item in model.predict_batch(requests_from_frame(frame))], dtype=object)
    metrics = priority_metrics(frame.priority, predicted)
    metrics['recall_critical_count'] = (
        f"{int(((frame.priority.to_numpy() == 'critical') & (predicted == 'critical')).sum())}/"
        f"{int((frame.priority == 'critical').sum())}"
    )
    metrics['recall_high_count'] = (
        f"{int(((frame.priority.to_numpy() == 'high') & (predicted == 'high')).sum())}/"
        f"{int((frame.priority == 'high').sum())}"
    )
    return metrics, predicted


def dangerous_rows(frame: pd.DataFrame, predicted, split: str) -> pd.DataFrame:
    labels = frame.priority.to_numpy()
    predicted = np.asarray(predicted)
    mask = (labels == 'critical') & np.isin(predicted, ['low', 'medium'])
    found = frame.loc[mask, [
        'request_id', 'instruction', 'previous_dialogue', 'policy_context', 'priority',
    ]].copy()
    found['split'] = split
    found['predicted'] = predicted[mask]
    return found


def pair_report(frame: pd.DataFrame, predicted) -> dict:
    work = frame.copy()
    work['predicted'] = np.asarray(predicted)
    groups = []
    for instruction, part in work.groupby('instruction', sort=False):
        if len(part) != 2:
            continue
        true = part.priority.tolist()
        pred = part.predicted.tolist()
        groups.append({
            'instruction': instruction,
            'true': true,
            'predicted': pred,
            'both_correct': true == pred,
            'labels_differ': true[0] != true[1],
            'prediction_differs': pred[0] != pred[1],
        })
    both = sum(item['both_correct'] for item in groups)
    return {
        'n_pairs': len(groups),
        'both_correct': both,
        'pair_accuracy': None if not groups else both / len(groups),
        'pairs': groups,
    }


def plot_bars(results: pd.DataFrame, stage: str, path: Path, title: str):
    part = results.loc[results.stage == stage].copy()
    if part.empty:
        return
    part = part.sort_values('macro_f1_mean')
    labels = (
        part['algorithm'].astype(str) + ' ' + part['field_set'].astype(str)
        + ' ' + part['ngram'].astype(str) + ' ' + part['class_weight'].astype(str)
        + ' ' + part['dataset'].astype(str)
    )
    plt.figure(figsize=(10, max(3, 0.35 * len(part))))
    plt.barh(labels, part.macro_f1_mean, xerr=part.macro_f1_std, color='#1f4e79')
    plt.xlabel('Group CV Macro F1')
    plt.title(title)
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    cache: dict[tuple, tuple[dict, np.ndarray]] = {}
    results = []

    def evaluate(stage: str, dataset: str, spec: Spec, extra: dict | None = None):
        key = spec.key(dataset, 'cv')
        if key not in cache:
            print(f'CV {stage:16} {dataset:24} {spec.algorithm:8} {spec.field_set:22} {spec.ngram} {spec.class_weight}')
            summary, oof = cross_validate(frames[dataset], texts_for(frames[dataset], spec.fields), spec)
            cache[key] = (summary, oof)
            print(
                f"  macro {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f} "
                f"rec_c {summary['recall_critical_mean']:.4f} "
                f"downgrades {summary['dangerous_downgrades']}"
            )
        summary, oof = cache[key]
        results.append(row_from(stage, dataset, spec, summary, extra))
        return summary, oof

    reference = Spec(
        algorithm='svc', fields=FIELD_SETS['instruction_context'], field_set='instruction_context',
        ngram=(1, 3), analyzer='word', C=1.0, class_weight='balanced',
    )

    for name in FIELD_SETS:
        evaluate('features', 'safety_core', Spec(
            algorithm='svc', fields=FIELD_SETS[name], field_set=name,
            ngram=(1, 2), C=1.0, class_weight='balanced',
        ))

    representations = []
    for ngram, analyzer in (((1, 1), 'word'), ((1, 2), 'word'), ((1, 3), 'word'), ((3, 5), 'char_wb')):
        for field_name in ('instruction', 'instruction_context'):
            spec = Spec(
                algorithm='svc', fields=FIELD_SETS[field_name], field_set=field_name,
                ngram=ngram, analyzer=analyzer, C=1.0, class_weight='balanced',
            )
            evaluate('representation', 'safety_core', spec)
            representations.append(spec)

    representation_rows = [item for item in results if item['stage'] == 'representation' and item['eligible']]
    best_representation = max(representation_rows, key=lambda item: (
        item['macro_f1_mean'], item['recall_critical_mean'], -item['dangerous_downgrades'],
    ))
    tuned_fields = tuple(best_representation['fields'])
    tuned_name = best_representation['field_set']
    tuned_ngram = tuple(best_representation['ngram'])
    tuned_analyzer = best_representation['analyzer']

    def family(field_name, ngram, analyzer):
        fields = FIELD_SETS[field_name]
        yield Spec('dummy', fields, field_name, ngram=ngram, analyzer=analyzer, class_weight='none')
        for k in (3, 7, 15, 25):
            for weights in ('uniform', 'distance'):
                yield Spec(
                    'knn', fields, field_name, ngram=ngram, analyzer=analyzer,
                    knn_k=k, knn_weights=weights, class_weight='none',
                )
        for algorithm in ('logreg', 'svc'):
            for reg_c in (0.1, 0.25, 1.0, 4.0):
                for weight in ('none', 'balanced'):
                    yield Spec(
                        algorithm, fields, field_name, ngram=ngram, analyzer=analyzer,
                        C=reg_c, class_weight=weight,
                    )

    families = {(tuned_name, tuned_ngram, tuned_analyzer)}
    families.add(('instruction_context', (1, 3), 'word'))
    for field_name, ngram, analyzer in families:
        for spec in family(field_name, ngram, analyzer):
            try:
                evaluate('algorithms', 'safety_core', spec)
            except Exception as exc:
                print(f'  пропуск {spec.algorithm} {spec.field_set}: {type(exc).__name__}: {exc}')

    algorithm_rows = [item for item in results if item['stage'] == 'algorithms' and item['eligible'] and item['algorithm'] != 'dummy']
    leader = max(algorithm_rows, key=lambda item: (
        item['macro_f1_mean'], item['recall_critical_mean'], -item['dangerous_downgrades'],
    ))
    leader_spec = Spec(
        algorithm=leader['algorithm'], fields=tuple(leader['fields']), field_set=leader['field_set'],
        ngram=tuple(leader['ngram']), analyzer=leader['analyzer'], C=float(leader['C']),
        class_weight=leader['class_weight'], knn_k=int(leader['knn_k']),
        knn_weights=leader['knn_weights'], oversample=False,
    )
    for weight, oversample_flag in (
        ('critical_x2', False), ('critical_x4', False), ('none', True),
    ):
        if leader_spec.algorithm == 'knn' and weight != 'none':
            continue
        evaluate('imbalance', 'safety_core', Spec(
            algorithm=leader_spec.algorithm, fields=leader_spec.fields, field_set=leader_spec.field_set,
            ngram=leader_spec.ngram, analyzer=leader_spec.analyzer, C=leader_spec.C,
            class_weight=weight, knn_k=leader_spec.knn_k, knn_weights=leader_spec.knn_weights,
            oversample=oversample_flag,
        ))

    for dataset in ('curated_filled', 'curated_original_core', 'full_filled', 'full_original_core'):
        evaluate('datasets', dataset, leader_spec)
    if leader_spec.key('safety_core', 'cv') != reference.key('safety_core', 'cv'):
        for dataset in ('safety_core', 'curated_filled', 'curated_original_core'):
            evaluate('reference', dataset, reference)
    else:
        evaluate('reference', 'curated_filled', reference)
        evaluate('reference', 'curated_original_core', reference)

    two_stage_summaries = {}
    for dataset, spec in (
        ('safety_core', leader_spec),
        ('curated_original_core', leader_spec),
    ):
        print(f'CV two_stage          {dataset}')
        summary, oof, detector_spec = cross_validate_two_stage(
            frames[dataset], texts_for(frames[dataset], spec.fields), spec,
        )
        print(
            f"  macro {summary['macro_f1_mean']:.4f} threshold {summary['threshold']:.4f} "
            f"rec_c {summary['recall_critical_mean']:.4f}"
        )
        results.append(row_from(
            'two_stage', dataset, spec, summary,
            {'threshold': summary['threshold'], 'detector': asdict(detector_spec)},
        ))
        two_stage_summaries[dataset] = (summary, oof, detector_spec)

    selected = None
    for item in results:
        if item['eligible'] and better(item, selected):
            selected = item
    if selected is None:
        raise SystemExit('Нет допустимой конфигурации')

    selected_spec = Spec(
        algorithm=selected['algorithm'],
        fields=tuple(selected['fields']),
        field_set=selected['field_set'],
        ngram=tuple(selected['ngram']),
        analyzer=selected['analyzer'],
        min_df=int(selected['min_df']),
        sublinear_tf=bool(selected['sublinear_tf']),
        C=float(selected['C']),
        class_weight=selected['class_weight'],
        knn_k=int(selected['knn_k']),
        knn_weights=selected['knn_weights'],
        oversample=bool(selected['oversample']),
    )
    use_two_stage = selected['stage'] == 'two_stage'
    train_frame = frames[selected['dataset']]
    train_texts = texts_for(train_frame, selected_spec.fields)
    train_labels = train_frame.priority.to_numpy()

    if use_two_stage:
        summary, _, detector_spec = two_stage_summaries[selected['dataset']]
        threshold = float(summary['threshold'])
        detector = fit_pipeline(
            detector_spec, train_texts, np.where(train_labels == 'critical', 'critical', 'rest'),
        )
        rest = fit_pipeline(selected_spec, train_texts[train_labels != 'critical'], train_labels[train_labels != 'critical'])
        bundle = {
            'kind': 'two_stage',
            'detector': detector,
            'rest': rest,
            'threshold': threshold,
            'fields': list(selected_spec.fields),
        }
        from src.ml.critical_detector import TwoStagePriorityClassifier

        model = TwoStagePriorityClassifier(
            detector, rest, threshold, selected_spec.fields, MODEL_VERSION,
        )
        architecture = 'two_stage'
    else:
        pipeline = fit_pipeline(selected_spec, train_texts, train_labels)
        bundle = {'kind': 'four_class', 'pipeline': pipeline, 'fields': list(selected_spec.fields)}
        from src.ml.priority import PriorityClassifier

        model = PriorityClassifier(pipeline, selected_spec.fields, MODEL_VERSION)
        architecture = 'four_class'
        threshold = None

    if use_two_stage:
        oof = two_stage_summaries[selected['dataset']][1]
    else:
        cached = cache.get(selected_spec.key(selected['dataset'], 'cv'))
        if cached is None:
            _, oof = cross_validate(train_frame, train_texts, selected_spec)
        else:
            _, oof = cached
    core = train_frame.fold >= 0
    oof_metrics = priority_metrics(train_labels[core], oof[core.to_numpy()])
    confusion = confusion_matrix(train_labels[core], oof[core.to_numpy()], labels=LABELS)

    diagnostic = {}
    views = {
        'original_validation': load_splits('priority', view='original')['validation'],
        'original_test': load_splits('priority', view='original')['test'],
        'complete_validation': load_splits('priority')['validation'],
        'complete_test': load_splits('priority')['test'],
        'original_stress': read_csv(ROOT / 'qa/original_safety_stress_test.csv'),
        'filled_stress': read_csv(ROOT / 'data/evaluation/safety_stress_test.csv'),
        'contrasts': read_csv(ROOT / 'data/evaluation/new_context_contrasts.csv'),
    }
    errors = []
    external = {}
    predictions = {}
    for name, frame in views.items():
        metrics, predicted = external_report(model, frame, selected_spec.fields)
        external[name] = {key: value for key, value in metrics.items() if key != 'per_fold_macro_f1'}
        predictions[name] = predicted
        errors.append(dangerous_rows(frame, predicted, name))
        print(f"{name:22} macro {metrics['macro_f1']:.4f} critical {metrics['recall_critical_count']} high {metrics['recall_high_count']}")

    oof_errors = train_frame.loc[core, ['request_id', 'instruction', 'previous_dialogue', 'policy_context', 'priority']].copy()
    oof_errors['predicted'] = oof[core.to_numpy()]
    oof_errors['split'] = 'group_cv_oof'
    oof_downgrades = oof_errors[
        (oof_errors.priority == 'critical') & oof_errors.predicted.isin(['low', 'medium'])
    ]
    errors.append(oof_downgrades)
    error_table = pd.concat(errors, ignore_index=True) if errors else pd.DataFrame()
    pairs = pair_report(views['contrasts'], predictions['contrasts'])

    sample = train_texts[:32]
    requests = [
        GuestRequest(instruction=str(text).split('\n')[0] or 'проверка')
        for text in sample
    ]
    for _ in range(3):
        model.predict_batch(requests[:1])
    single_started = perf_counter()
    model.predict(requests[0])
    single_ms = (perf_counter() - single_started) * 1000
    batch_started = perf_counter()
    model.predict_batch(requests)
    batch_ms = (perf_counter() - batch_started) * 1000

    research_recall = selected['recall_critical_mean'] >= 0.80
    metrics_document = {
        'selection_metric': 'macro_f1',
        'selection_protocol': 'group_cv_manifest_3_folds',
        'selection_rule': [
            'максимум средней Macro F1 по фолдам 0, 1 и 2',
            'затем максимум среднего Recall critical',
            'затем минимум Critical→low/medium',
            'затем максимум минимальной Macro F1 фолда',
            'при равенстве предпочтителен Safety Core',
        ],
        'excluded_from_selection': 'filled dialogue/policy на held-out: реконструированный шаблон решения',
        'stress_used_for_selection': False,
        'research_recall_critical_threshold': 0.80,
        'research_recall_critical_met': bool(research_recall),
        'published_reference': PUBLISHED,
        'selected': {
            'architecture': architecture,
            'dataset': selected['dataset'],
            'stage': selected['stage'],
            'group_cv': {
                key: selected[key]
                for key in (
                    'macro_f1_mean', 'macro_f1_std', 'macro_f1_min',
                    'recall_high_mean', 'recall_critical_mean', 'recall_critical_min',
                    'precision_critical_mean', 'dangerous_downgrades',
                )
            },
            'oof': oof_metrics,
            'threshold': threshold,
        },
        'external_after_selection': external,
        'contrast_pairs': {
            'n_pairs': pairs['n_pairs'],
            'both_correct': pairs['both_correct'],
            'pair_accuracy': pairs['pair_accuracy'],
        },
        'inference': {
            'single_ms': round(single_ms, 3),
            'batch_32_ms': round(batch_ms, 3),
            'batch_size': len(requests),
        },
        'note': (
            'Опубликованный Group CV Safety Core 0.8352 воспроизводится конфигурацией '
            'LinearSVC C=1, word TF-IDF (1, 3), class_weight=balanced на исходных входах. '
            'Опубликованный stress Macro F1 этой процедурой не воспроизводится и не использовался для выбора.'
        ),
    }

    manifest = {
        'task': 'priority',
        'model_version': MODEL_VERSION,
        'contract_version': '1',
        'dataset_version': 'Refined',
        'dataset': selected['dataset'],
        'dataset_sha256': {
            'original_triage_train': sha256(ROOT / 'qa/original_triage_train.csv'),
            'triage_curated_train': sha256(ROOT / 'data/processed/triage_curated_train.csv'),
            'group_cv_manifest': sha256(ROOT / 'qa/group_cv_manifest.csv'),
            'master_csv_expected': '4652cddb0c233a095c5d7e7a496a2056ce5c29bfb8d18ea92e76c363f4b8363f',
        },
        'algorithm': selected_spec.algorithm,
        'architecture': architecture,
        'hyperparameters': {
            'C': selected_spec.C,
            'class_weight': selected_spec.class_weight,
            'ngram': list(selected_spec.ngram),
            'analyzer': selected_spec.analyzer,
            'min_df': selected_spec.min_df,
            'sublinear_tf': selected_spec.sublinear_tf,
            'oversample': selected_spec.oversample,
            'knn_k': selected_spec.knn_k,
            'knn_weights': selected_spec.knn_weights,
            'threshold': threshold,
            'logistic_alpha': None if selected_spec.algorithm != 'logreg' else 1.0 / selected_spec.C,
        },
        'input_fields': list(selected_spec.fields),
        'forbidden_fields': ['request_id', 'property_id', 'intent', 'category', 'needs_escalation', 'triage_action', 'has_typos'],
        'training_split': 'qa/group_cv_manifest.csv folds on the selected dataset',
        'selection_metric': 'macro_f1',
        'selection_protocol': 'group_cv',
        'preprocessing_version': 'compose_fields_newline_1',
        'random_seed': RANDOM_SEED,
        'score_kind': 'decision_function' if architecture == 'two_stage' or selected_spec.algorithm == 'svc' else 'probability',
        'two_stage_scores': 'decision score детектора и оценка второго этапа не лежат на одной шкале',
        'dependencies': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'scikit-learn': sklearn.__version__,
        },
        'commit': git_commit(),
        'artifact_files': ['model.joblib', 'labels.json', 'metrics.json'],
        'experimental_only': True,
        'labels': LABELS,
    }
    save_bundle(ARTIFACT_DIR, bundle, jsonable(manifest), jsonable(metrics_document))

    table = pd.json_normalize(results)
    table.to_csv(EXPERIMENT_DIR / 'cv_results.csv', index=False)
    pd.DataFrame(confusion, index=LABELS, columns=LABELS).to_csv(EXPERIMENT_DIR / 'oof_confusion_matrix.csv')
    oof_table = train_frame.loc[core, ['request_id', 'instruction', 'priority']].copy()
    oof_table['predicted'] = oof[core.to_numpy()]
    oof_table.to_csv(EXPERIMENT_DIR / 'oof_predictions.csv', index=False)
    error_table.to_csv(EXPERIMENT_DIR / 'dangerous_errors.csv', index=False)
    (EXPERIMENT_DIR / 'selection.json').write_text(
        json.dumps(jsonable({'selected': selected, 'metrics': metrics_document}), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (EXPERIMENT_DIR / 'contrast_pairs.json').write_text(
        json.dumps(jsonable(pairs), ensure_ascii=False, indent=2), encoding='utf-8',
    )
    for name, frame in views.items():
        exported = frame[['request_id', 'instruction', 'priority']].copy()
        exported['predicted'] = predictions[name]
        exported.to_csv(EXPERIMENT_DIR / f'{name}_predictions.csv', index=False)
    plot_bars(table, 'features', EXPERIMENT_DIR / 'feature_ablation.png', 'Признаки, Safety Core, LinearSVC C=1')
    plot_bars(table, 'algorithms', EXPERIMENT_DIR / 'algorithms.png', 'Алгоритмы на выбранном представлении')
    print('\nВыбрано:', architecture, selected['dataset'], selected_spec.algorithm, selected_spec.field_set, selected_spec.ngram)
    print(f"Group CV Macro F1 {selected['macro_f1_mean']:.4f}, Recall critical {selected['recall_critical_mean']:.4f}")
    print('Критерий Recall critical ≥ 0.80:', 'выполнен' if research_recall else 'не выполнен')
    print('Артефакт:', ARTIFACT_DIR)


if __name__ == '__main__':
    main()
