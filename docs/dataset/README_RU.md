# AI Concierge — Refined (Checkpoint 3)

Основной файл: `data/samples/data_ai_assistant.csv`. 21 972 строки, 14 столбцов, 61 intent; UTF-8 BOM, разделитель `;`, без пустых ячеек. Все тексты и ID предыдущего Complete сохранены. 5 912 контекстов переработаны, 1 252 бинарные метки изменены; 31 ранее восстановленная метка приоритета исправлена (8 High→Critical, 23 High→Medium). Исходная разметка Safety и все прежние validation/test сохранены. Технические сведения о происхождении и изменения находятся в `qa/`, не в модельных CSV.

## Как использовать

| Файл | Назначение |
|---|---|
| data/samples/data_ai_assistant.csv | Единый полный корпус для EDA, не подавать целиком в обучение |
| data/processed/intent_train.csv, intent_validation.csv, intent_test.csv | Фиксированные разбиения intent |
| data/processed/triage_train.csv, escalation_train.csv | Полный заполненный train, слабые метки; экспериментальный вариант, не предпочтительный |
| data/processed/triage_curated_train.csv, escalation_curated_train.csv | Отобранные обучающие записи (core + ограниченная контекстная доразметка; для priority также выборка исправленных приоритетов) |
| data/processed/context_curated_train.csv | 645 контекстных записей, обе метки в каждом из 31 представленного intent |
| data/processed/priority_corrected_train.csv | Исправленные приоритеты, доступные для train |
| data/evaluation/new_context_contrasts.csv | 18 тестовых пар, 36 обращений; не обучать |
| data/evaluation/tone_robustness_test.csv | 8 пар с изменением тона; диагностика поверх контрфактического набора |
| qa/original_*.csv | Исходные входы и метки Safety для воспроизводимой оценки; здесь намеренно сохранены пустые поля исходных данных, это аудит, не заполненная модельная таблица |
| qa/revision_audit.csv | История переразметки; не использовать как признаки |
| qa/group_cv_*.csv | Групповая CV, выбор моделей и финальные диагностические метрики |
| models/*.joblib | Обученные модели и векторизаторы; экспериментальные, только для доверенной локальной загрузки |

Поля `property_id` и `policy_context` у значительной части обращений описывают условные профили объектов, не реальные журналы. История и правила реконструированы как сценарии; они не являются доказательством фактических обстоятельств. Полный корпус сохраняет слабые метки и шаблонные контексты. Модельные CSV заполнены, а для core при обучении и при сравнении на тестах фактически используются исходные поля `qa/original_*` (отсутствующий контекст не подменяется реконструированными сведениями). Для точного воспроизведения запускайте скрипты, а не случайно разбивайте master. В контрфактических парах совпадение текста внутри пары намеренно; они вне master/train. Ни одна из новых пар не использовалась для подбора модели.

## Воспроизведение из готового архива

```bash
python -m pip install -r requirements.txt
python scripts/train.py
python scripts/group_cv.py
python scripts/tune_intent.py
python scripts/tone_test.py
python scripts/validate.py
python scripts/final_audit.py
python scripts/inference.py --text 'Не получается подключиться к сети' --history 'На телефоне интернет работает' --policy 'Инструкция гостевой сети доступна'
```

`train.py` использует сохранённый предыдущий Complete train из `qa/complete_train.csv`. Для полной пересборки и проверки со старыми архивами:

```bash
python scripts/revise.py --complete /path/to/AI_Concierge_Complete --safety /path/to/AI_Concierge_Checkpoint3_Safety
python scripts/build_contrasts.py
python scripts/train.py --complete /path/to/AI_Concierge_Complete
python scripts/group_cv.py
python scripts/tune_intent.py
python scripts/tone_test.py
python scripts/validate.py --complete /path/to/AI_Concierge_Complete --safety /path/to/AI_Concierge_Checkpoint3_Safety
```

## Методология

Intent: TF-IDF и KNN / LinearSVC / LogisticRegression; подбор параметров на validation, Macro F1 по 61 классу. Triage: текст, конкатенация текста и контекста, отдельные TF-IDF пространства и context-only; исходное ядро vs весь Complete vs Refined vs отобранные записи. Не использовать `intent`, `category`, `priority`, `needs_escalation`, `triage_action`, ID или QA-метаданные как признаки эскалации/приоритета. IntentMajority использует известный intent исключительно как контрольный диагностический baseline. Групповая CV: три фолда, целые группы исходного core исключаются из всех вариантов train, оцениваются только исходные core записи. Выбор по среднему Macro F1 среди конфигураций с CV Recall Critical ≥0,80 или Recall Escalation ≥0,85 соответственно; если ни одна не удовлетворяет, выбирается максимальный Macro F1, без утверждения о прохождении порога. Дополнительные тесты не используются для выбора. Старый validation и test неоднократно использовались, поэтому оценки диагностические. 172 вопроса на основе материалов — прежний пул кандидатов, не независимая человеческая разметка.

## Ограничения

Данные исследовательские. Источники и статус разметки нельзя скрывать в научном отчёте. Устранение структурных ошибок не подтверждает истинность всех меток. Шаблоны в восстановленных полях по-прежнему встречаются; часть корреляции intent/эскалация закономерна, часть является следствием генерации контекстов. Модель безопасности требует утверждённого регламента, отдельного контроля угроз и независимого экспертного теста. Не использовать как автономное средство принятия решений при опасности. Согласование метрики с куратором и самостоятельный сбор/разметка вопросов командой остаются необходимыми.
