"""Фиксация классической Intent-модели и однократная финальная оценка."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

# Поддерживаем запуск как из корня, так и по пути к скрипту.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.datasets import INTENTS, load_splits
from src.ml.intent_classical import MODEL_VERSION, ClassicalIntentClassifier, load_model
from src.ml.preprocessing import PREPROCESSING_VERSION, preprocess_batch, tokenize_text

OUT = ROOT / 'experiments/intent_classical'
ART = ROOT / 'artifacts/intent_classical'
LABELS = sorted(INTENTS)


def sha256(path):
    """Вычисляет контрольную сумму файла."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def check_protocol(*, for_api=False):
    """Проверяет зафиксированную конфигурацию и идентичность исходных выборок."""
    selection = read_json(OUT / 'stage3_selection.json')
    if selection['selected_by_oof'] != 'ensemble_linear' or selection['word_mode'] != 'spacy_lemma':
        raise ValueError('Конфигурация отличается от согласованного результата этапа 3.')
    if selection['test_used_for_modeling'] or selection['preprocessing_version'] != PREPROCESSING_VERSION:
        raise ValueError('Нарушен протокол или изменилась версия предобработки.')
    for part in ('train', 'validation'):
        if sha256(ROOT / f'data/processed/intent_{part}.csv') != selection['split_sha256'][part]:
            raise ValueError(f'Контрольная сумма выборки {part} изменилась.')
    if sha256(ROOT / 'qa/split_manifest.csv') != selection['manifest_sha256']:
        raise ValueError('Изменился манифест разбиения.')
    if selection['labels'] != LABELS:
        raise ValueError('Список классов изменился.')
    # Для API отдельно проверена сборка на версии scikit-learn из uv.lock.
    for name, expected in selection['dependencies'].items():
        if for_api and name == 'scikit-learn':
            expected = '1.10.0'
        if version(name) != expected:
            raise ValueError(f'Версия {name} отличается: {version(name)} вместо {expected}.')
    # В образе API используем актуальный патч Python 3.12. Исходный эксперимент
    # по-прежнему требует полного совпадения версии интерпретатора.
    if for_api and sys.version_info[:2] != (3, 12):
        raise ValueError('Для сборки API требуется Python 3.12.')
    if not for_api and platform.python_version() != selection['python']:
        raise ValueError('Версия Python отличается от этапа 3.')
    return selection


def metrics(y, pred):
    """Вычисляет метрики по одному и тому же словарю классов."""
    return {'macro_f1': float(f1_score(y, pred, labels=LABELS, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, pred, labels=LABELS, average='weighted', zero_division=0)),
            'accuracy': float(accuracy_score(y, pred))}


def benchmark(predict, texts):
    """Сравнивает время полного прогретого инференса одного текста и батча."""
    rng = np.random.default_rng(42)
    batch = [texts[i] for i in rng.choice(len(texts), min(128, len(texts)), replace=False)]
    predict(batch)
    batch_times, single_times = [], []
    for _ in range(3):
        start = perf_counter()
        predict(batch)
        batch_times.append(1000 * (perf_counter() - start) / len(batch))
    for text in batch[:20]:
        start = perf_counter()
        predict([text])
        single_times.append(1000 * (perf_counter() - start))
    return {'batch_ms_per_text': float(np.median(batch_times)),
            'single_ms': float(np.median(single_times)), 'batch_size': len(batch)}


def train_and_export(*, for_api=False):
    """Обучает ансамбль на Train и сохраняет полный компонент инференса."""
    selection = check_protocol(for_api=for_api)
    if (ART / 'model.joblib').exists() or (OUT / 'final_test_metrics.csv').exists():
        raise FileExistsError('Итоговый артефакт или результаты Test уже существуют. Не перезаписываем их.')
    splits = load_splits('intent', root=ROOT)
    train, validation = splits['train'], splits['validation']
    del splits  # Test не участвует в обучении и выборе конфигурации.
    start = perf_counter()
    model_version = f'{MODEL_VERSION}+local' if for_api else MODEL_VERSION
    model = ClassicalIntentClassifier(word_mode=selection['word_mode'], model_version=model_version)
    model.fit(train.instruction, train.intent)
    fit_seconds = perf_counter() - start
    pred = model.predict_labels(validation.instruction)
    val = metrics(validation.intent, pred)
    if abs(val['macro_f1'] - selection['selected_validation_macro_f1']) > 1e-6:
        raise RuntimeError(f'Validation Macro F1 не воспроизводится: {val["macro_f1"]:.8f}. Проверьте окружение.')
    speed = benchmark(model.predict_labels, validation.instruction.tolist())
    ART.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.training-', dir=ART) as temporary:
        staging = Path(temporary)
        path = staging / 'model.joblib'
        joblib.dump(model, path, compress=3)
        # Проверяем весь Validation после загрузки и несколько запросов в новом процессе.
        reloaded = load_model(path)
        if not np.array_equal(pred, reloaded.predict_labels(validation.instruction)):
            raise RuntimeError('Предсказания после загрузки отличаются.')
        sample = validation.instruction.head(5).tolist()
        probe = ('import json; from src.ml.intent_classical import load_model; '
                 'import sys; m=load_model(sys.argv[1]); print(json.dumps(m.predict_labels(json.loads(input())).tolist()))')
        completed = subprocess.run([sys.executable, '-c', probe, str(path)], cwd=ROOT, input=json.dumps(sample),
                                   text=True, capture_output=True, check=True)
        if json.loads(completed.stdout.strip()) != model.predict_labels(sample).tolist():
            raise RuntimeError('Предсказания в новом процессе отличаются.')
        master = ROOT / 'data/samples/data_ai_assistant_v2.csv'
        git_commit = git_dirty = None
        if (ROOT / '.git').exists():
            commit = subprocess.run(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=False,
            )
            status = subprocess.run(
                ['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=False,
            )
            git_commit = commit.stdout.strip() if commit.returncode == 0 else None
            git_dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        dependencies = {name: version(name) for name in selection['dependencies']}
        for name in ('joblib', 'threadpoolctl', 'pymorphy3-dicts-ru'):
            dependencies[name] = version(name)
        manifest = {
            'task': 'intent', 'model_version': model.model_version, 'contract_version': '1',
            'dataset_version': 'Refined', 'dataset_sha256': sha256(master) if master.is_file() else None,
            'algorithm': 'ensemble_linear', 'input_fields': ['instruction'],
            'training_split': 'data/processed/intent_train.csv', 'training_rows': len(train),
            'split_sha256': selection['split_sha256'], 'manifest_sha256': selection['manifest_sha256'],
            'selection_metric': 'macro_f1', 'selection_protocol': 'group_cv_oof_3_folds',
            'preprocessing_version': PREPROCESSING_VERSION, 'random_seed': 42,
            'word_mode': selection['word_mode'], 'weights': [1/3, 1/3, 1/3],
            'parameters': {'char_svc': {'analyzer': 'char', 'ngram_range': [2, 5], 'min_df': 2, 'sublinear_tf': True, 'C': 1.0},
                           'hybrid': {'word_ngram': [1, 2], 'char_analyzer': 'char_wb',
                                      'char_ngram': [3, 5], 'char_weight': 2.0,
                                      'min_df': 2, 'sublinear_tf': True, 'normalizer': 'l2'},
                           'hybrid_svc': {'C': 1.0}, 'hybrid_lr': {'C': 16.0},
                           'class_weight': 'balanced', 'score_normalization': 'per_request_zscore'},
            'python': platform.python_version(), 'platform': platform.platform(), 'dependencies': dependencies,
            'git_commit': git_commit, 'git_worktree_dirty': git_dirty,
            'artifact_files': ['model.joblib', 'labels.json'], 'model_sha256': sha256(path),
            'score_kind': 'decision_function', 'scores_are_probabilities': False, 'experimental_only': True,
            'source_sha256': {name: sha256(ROOT / name) for name in ('src/ml/preprocessing.py', 'src/ml/intent_classical.py', 'scripts/train_intent_classical.py')},
        }
        write_json(staging / 'manifest.json', manifest)
        write_json(staging / 'labels.json', LABELS)
        write_json(staging / 'metrics.json', {'validation': val, 'group_cv': {'oof_macro_f1': selection['selected_oof_macro_f1']},
                                          'test': None, 'fit_seconds': fit_seconds, 'inference': speed,
                                          'reload_verified': True, 'fresh_process_verified': True})
        # Публикуем модель последней, только после успешной проверки всех файлов.
        for name in ('manifest.json', 'labels.json', 'metrics.json', 'model.joblib'):
            (staging / name).replace(ART / name)
    print(json.dumps({'validation': val, 'fit_seconds': fit_seconds, 'inference': speed}, ensure_ascii=False, indent=2))
    print('Модель сохранена. Повторная загрузка и новый процесс проверены.')


def make_finalist(item):
    """Восстанавливает три заранее выбранные конфигурации этапа 2."""
    c = item['features']
    # В переданных результатах финалисты используют только char или hybrid.
    word_params = {'ngram_range': tuple(c['word_ngram']), 'min_df': c['word_min_df'],
                   'lowercase': True, 'sublinear_tf': c['sublinear_tf']}
    if c['tokenizer'] == 'spacy':
        word_params.update(tokenizer=tokenize_text, token_pattern=None)
    elif c['tokenizer'] != 'default':
        raise ValueError('Неизвестный токенизатор финалиста.')
    word = Pipeline([('preprocessing', FunctionTransformer(preprocess_batch, validate=False, kw_args={'mode': c['mode']})),
                     ('tfidf', TfidfVectorizer(**word_params))])
    char = Pipeline([('preprocessing', FunctionTransformer(preprocess_batch, validate=False, kw_args={'mode': 'minimal'})),
                     ('tfidf', TfidfVectorizer(analyzer=c['char_analyzer'], ngram_range=tuple(c['char_ngram']),
                                               min_df=c['char_min_df'], sublinear_tf=c['sublinear_tf'], lowercase=True))])
    if c['family'] == 'char':
        features = char
    elif c['family'] == 'hybrid':
        features = Pipeline([('union', FeatureUnion([('word', word), ('char', char)],
                                                     transformer_weights={'word': 1.0, 'char': c['char_weight']})),
                             ('norm', Normalizer())])
    else:
        raise ValueError(f'Неожиданное семейство признаков: {c["family"]}')
    estimators = {'LinearSVC': LinearSVC(random_state=42, max_iter=5000),
                  'Logistic Regression': LogisticRegression(random_state=42, max_iter=1500, solver='lbfgs'),
                  'KNN': KNeighborsClassifier(algorithm='brute', n_jobs=1)}
    estimator = estimators[item['model']].set_params(**item['params'])
    return Pipeline([('features', features), ('classifier', estimator)])


def evaluate_test():
    """Оценивает зафиксированный ансамбль и финалистов без изменения выбора."""
    selection = check_protocol()
    if (OUT / 'final_test_metrics.csv').exists():
        raise FileExistsError('Финальная оценка уже выполнена. Не используйте Test для повторного подбора.')
    manifest = read_json(ART / 'manifest.json')
    stored = read_json(ART / 'metrics.json')
    if stored['test'] is not None or manifest['model_sha256'] != sha256(ART / 'model.joblib'):
        raise ValueError('Модель уже оценивалась или артефакт изменён.')
    if manifest['split_sha256'] != selection['split_sha256']:
        raise ValueError('Артефакт обучен на другом разбиении.')
    for name, expected in manifest['source_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'После фиксации модели изменился исходный код: {name}.')
    previous = read_json(OUT / 'stage2_selection.json')
    if previous['split_sha256'] != selection['split_sha256'] or previous['test_used_for_modeling']:
        raise ValueError('Нарушен протокол этапа 2.')
    splits = load_splits('intent', root=ROOT)
    train, validation, test = (splits[k] for k in ('train', 'validation', 'test'))
    # Сначала обучаем и проверяем все заранее зафиксированные конфигурации на Validation.
    predictors = {'ensemble_linear': load_model().predict_labels}
    validation_scores = {'ensemble_linear': selection['selected_validation_macro_f1']}
    fit_times = {'ensemble_linear': stored['fit_seconds']}
    with threadpool_limits(limits=1):
        for item in previous['finalists']:
            start = perf_counter()
            model = make_finalist(item)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(train.instruction, train.intent)
            name = item['model']
            fit_times[name] = perf_counter() - start
            val = metrics(validation.intent, model.predict(validation.instruction))
            if abs(val['macro_f1'] - item['validation_macro_f1']) > 1e-6:
                raise RuntimeError(f'Не воспроизведён финалист {name}: {val["macro_f1"]:.8f}. Test не оценивался.')
            validation_scores[name] = val['macro_f1']
            predictors[name] = model.predict
        speeds = {name: benchmark(predict, validation.instruction.tolist()) for name, predict in predictors.items()}
        # Единственный проход по Test после фиксации моделей и проверки воспроизводимости.
        predictions = {name: predict(test.instruction) for name, predict in predictors.items()}
    rows = []
    for name, pred in predictions.items():
        rows.append({'model': name, 'validation_macro_f1': validation_scores[name],
                     **metrics(test.intent, pred), **speeds[name], 'fit_seconds': fit_times[name]})
    result = pd.DataFrame(rows)
    pred = predictions['ensemble_linear']
    report = classification_report(test.intent, pred, labels=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.loc[LABELS].rename_axis('intent').to_csv(OUT / 'final_test_per_class.csv')
    pd.DataFrame(confusion_matrix(test.intent, pred, labels=LABELS), index=LABELS, columns=LABELS).to_csv(OUT / 'final_test_confusion.csv')
    errors = test[['request_id', 'instruction', 'intent', 'property_type', 'has_typos']].copy()
    errors['predicted_intent'] = pred
    errors.loc[errors.intent.ne(errors.predicted_intent)].to_csv(OUT / 'final_test_errors.csv', index=False)
    slices = []
    for name, values in predictions.items():
        for col in ('property_type', 'has_typos'):
            for value in test[col].unique():
                mask = test[col].eq(value).to_numpy(dtype=bool)
                truth = test.intent.to_numpy()[mask]
                classes = sorted(set(truth))
                slices.append({'model': name, 'slice': col, 'value': str(value), 'n': int(mask.sum()),
                               'n_classes': len(classes), 'accuracy': accuracy_score(truth, values[mask]),
                               'macro_f1_present': f1_score(truth, values[mask], labels=classes, average='macro', zero_division=0)})
    pd.DataFrame(slices).to_csv(OUT / 'final_test_slices.csv', index=False)
    stored['test'] = metrics(test.intent, pred)
    stored['test_sha256'] = sha256(ROOT / 'data/processed/intent_test.csv')
    stored['selected_model_changed_after_test'] = False
    write_json(ART / 'metrics.json', stored)
    result.to_csv(OUT / 'final_test_metrics.csv', index=False)
    print(result.to_string(index=False))
    print('Основная модель не изменена по результатам Test.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Обучение и финальная оценка классической Intent-модели.')
    parser.add_argument('--evaluate-test', action='store_true', help='Однократно оценить зафиксированные модели на Test.')
    args = parser.parse_args()
    if args.evaluate_test:
        evaluate_test()
    else:
        train_and_export()
