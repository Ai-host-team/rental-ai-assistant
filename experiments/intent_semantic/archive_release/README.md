# Зафиксированная версия Semantic Intent ML 1.1.0

Локально выбрана E5 с обработкой archive и Logistic Regression C=8, class_weight=None. L2-нормализация включена, PCA отсутствует. Префикс E5 — query: , максимальная длина 128, seed 42. Ревизия энкодера — 614241f622f53c4eeff9890bdc4f31cfecc418b3.

Конфигурация и SHA-256 классификатора сохранены в frozen_config.json до чтения test-строк. Использован уже обученный на train классификатор из validation-исследования. После фиксации параметры не менялись, train и validation не объединялись.

## Метрики

```text
                 model      split  macro_f1  weighted_f1  accuracy
e5_logistic_C4_minimal validation  0.697923     0.700673  0.715218
   e5_archive_logistic validation  0.716040     0.724401  0.736026
e5_logistic_C4_minimal       test  0.676669     0.711998  0.709713
   e5_archive_logistic       test  0.703421     0.729368  0.731175
```

Validation Macro F1 — 0.716040. Test Macro F1 — 0.703421, Weighted F1 — 0.729368, Accuracy — 0.731175. Изменение test Macro F1 относительно предыдущей E5 minimal/C=4 составило +2.675 п.п.

Test уже использовался при оценке предыдущих конфигураций. Этот результат является повторной диагностикой на том же наборе. Для нового независимого подтверждения нужен свежий отложенный набор или заранее согласованный протокол оценки. Подбор по результату этого запуска не проводился.

Обработка archive не меняла train-тексты, но меняла 1119 validation-текстов. Прирост согласуется с уменьшением различий оформления выборок. Исходные данные и метки сохранены. Все контрольные суммы data и qa совпали до и после работы, проверка записана в integrity.json.

## Локальная модель

Текущий адаптер загружает версию 1.1.0 из artifacts/intent_semantic/model. Полный архив с весами — artifacts/intent_semantic/intent_semantic_v1.1.0.zip, рядом SHA-256. Архив распакован в отдельный временный каталог, модель загружена в новом процессе, исходящие socket.connect заблокированы. Single и batch совпали, версия проверена явно.

Полный CPU-инференс на 256 validation-текстах с прогревом и тремя повторениями дал p50 21.11 мс и p95 23.63 мс. Это локальные замеры на Mac с четырьмя потоками Torch. Новая версия на MPS отдельно не измерялась.

Предыдущий модельный каталог сохранён в artifacts/intent_semantic/history/model_v1.0.0. Архив v1.0.0 сохранён. Предыдущие выбор конфигурации, результаты и измерения сохранены в previous_v1.0.0 внутри этого каталога отчёта. Ранние выводы относятся к соответствующим этапам исследования.

```python
from src.ml.contracts import GuestRequest
from src.ml.intent_semantic import load_model
model = load_model('artifacts/intent_semantic/model', device='cpu')
assert model.model_version == '1.1.0'
print(model.predict(GuestRequest('Не открывается дверь в квартиру')))
```

Для воспроизведения фиксации в новом рабочем окружении используется scripts/finalize_archive_intent.py после исходного исследования и validation-followup. Скрипт сохраняет историю, фиксирует параметры до оценки и экспортирует только эту конфигурацию. При уже выполненной оценке сохранённый результат читается из test_metrics.json.

Матрица ошибок, метрики классов и прогнозы новой модели находятся в experiments/intent_semantic/e5_archive_logistic. Сводные test_results.csv и selected_configs.json обновлены. Никаких изменений данных или разметки не выполнялось.
