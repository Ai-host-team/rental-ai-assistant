"""Summarize the additional validation-only E5 feature experiments."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score

from src.ml.datasets import INTENTS


def main():
    out = ROOT / "experiments/intent_semantic/validation_followup"
    rows = pd.read_csv(out / "validation_results.csv")
    best = pd.read_csv(out / "best_by_family.csv")
    protocol = json.loads((out / "protocol.json").read_text())
    reference = protocol["baseline_reproduced"]
    baseline = {
        "model": "current_E5_C4",
        "family": "current",
        "C": 4,
        "char_weight": None,
        **reference,
        "delta_macro_f1_pp": 0.0,
    }
    comparison = pd.concat([pd.DataFrame([baseline]), best], ignore_index=True)
    columns = [
        "model",
        "C",
        "char_weight",
        "macro_f1",
        "weighted_f1",
        "accuracy",
        "delta_macro_f1_pp",
    ]
    comparison[columns].to_csv(out / "comparison.csv", index=False)
    controlled = rows[
        rows.C.eq(4) & (rows.family.ne("hybrid") | rows.char_weight.eq(1))
    ]
    controlled[columns].to_csv(out / "controlled_comparison.csv", index=False)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    ax = sns.barplot(comparison, x="model", y="macro_f1")
    ax.set(title="Validation Macro F1 — лучшие конфигурации", ylim=(0, 1), xlabel="")
    ax.tick_params(axis="x", rotation=20)
    for i, row in enumerate(comparison.itertuples()):
        ax.text(i, row.macro_f1 + 0.012, f"{row.macro_f1:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(figures / "best_validation.png", dpi=150)
    plt.close()
    matrix = rows[rows.family.eq("hybrid")].pivot(
        index="char_weight", columns="C", values="macro_f1"
    )
    sns.heatmap(matrix, annot=True, fmt=".4f")
    plt.title("E5 + Char TF-IDF — validation Macro F1")
    plt.tight_layout()
    plt.savefig(figures / "hybrid_grid.png", dpi=150)
    plt.close()
    predictions = pd.read_csv(out / "validation_predictions.csv")
    actual = predictions.intent
    base_correct = actual.eq(predictions.baseline_prediction)
    paired, class_rows = [], []
    labels = sorted(INTENTS)
    base_f1 = f1_score(
        actual,
        predictions.baseline_prediction,
        labels=labels,
        average=None,
        zero_division=0,
    )
    for family in best.family:
        predicted = predictions[f"{family}_prediction"]
        correct = actual.eq(predicted)
        paired.append(
            {
                "family": family,
                "fixed_errors": int((~base_correct & correct).sum()),
                "new_errors": int((base_correct & ~correct).sum()),
                "correct": int(correct.sum()),
                "total": len(correct),
            }
        )
        values = f1_score(
            actual, predicted, labels=labels, average=None, zero_division=0
        )
        class_rows.extend(
            {
                "family": family,
                "intent": label,
                "baseline_f1": float(b),
                "candidate_f1": float(v),
                "delta_f1": float(v - b),
            }
            for label, b, v in zip(labels, base_f1, values)
        )
        predictions[~base_correct & correct].head(30).to_csv(
            out / f"{family}_fixed_examples.csv", index=False
        )
        predictions[base_correct & ~correct].head(30).to_csv(
            out / f"{family}_regressions.csv", index=False
        )
    pd.DataFrame(paired).to_csv(out / "paired_changes.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out / "class_deltas.csv", index=False)
    winner = best.loc[best.macro_f1.idxmax()]
    archive4 = controlled[controlled.model.eq("archive_C4")].iloc[0]
    hybrid4 = controlled[controlled.model.eq("hybrid_C4_w1")].iloc[0]
    minimal8 = rows[rows.model.eq("minimal_C8")].iloc[0]
    changes = pd.read_csv(out / "archive_changes.csv")
    lines = [
        "# Дополнительные эксперименты E5 на validation",
        "",
        f"Исходный результат воспроизведён — Macro F1 {reference['macro_f1']:.6f}.",
        "",
        "## Контролируемое сравнение",
        "",
        "При одинаковом C=4 и class_weight=None получены следующие значения.",
        "",
        f"- E5 minimal — {reference['macro_f1']:.6f}.",
        f"- E5 archive — {archive4.macro_f1:.6f}, изменение {archive4.delta_macro_f1_pp:+.3f} п.п.",
        f"- E5 + Char TF-IDF, вес 1 — {hybrid4.macro_f1:.6f}, изменение {hybrid4.delta_macro_f1_pp:+.3f} п.п.",
        "",
        "## Подбор в заданной сетке",
        "",
        (
            "Для каждой семьи проверены C=1,4,8. У гибрида проверены веса символьного блока 0.5,1,2. "
            "Словарь Char TF-IDF fit только на train, 3–5 символьных n-грамм char_wb, min_df=2, "
            f"фактический словарь {protocol['vocabulary_size']} признаков. "
            "Блоки нормализуются по L2, затем применяется вес, конкатенация и общая L2. "
            "Классификатор во всех случаях Logistic Regression, class_weight=None, seed=42."
        ),
        "",
        (
            f"Лучший результат в этой сетке — {winner.model}, Macro F1 {winner.macro_f1:.6f}, "
            f"изменение {winner.delta_macro_f1_pp:+.3f} п.п. относительно исходного результата."
        ),
        "",
        (
            f"Само увеличение C до 8 на исходных признаках дало {minimal8.macro_f1:.6f} "
            f"({minimal8.delta_macro_f1_pp:+.3f} п.п.). Это отдельный контроль влияния регуляризации."
        ),
        "",
        "```text",
        comparison[columns].to_string(index=False),
        "```",
        "",
        "## Интерпретация и ограничения",
        "",
        (
            "archive удаляет некоторые шаблонные фразы и эмоциональные вводные только в представлении текста. "
            "Исходные CSV, строки и метки сохранены. Изменения текста и примеры записаны отдельно."
        ),
        "",
        changes.to_string(index=False),
        "",
        (
            "В текущем train archive не изменил ни одного из 11351 текстов. "
            "В validation изменены 1119 из 2451 текстов. Следовательно, прирост "
            "согласуется с уменьшением различий оформления выборок. Это не "
            "доказательство универсальной пользы удаления эмоциональных фраз. "
            "Причина исходного различия требует отдельного анализа подготовки данных. "
            "В этом эксперименте исходные данные не менялись."
        ),
        "",
        (
            "Char TF-IDF добавляет локальные буквенные шаблоны к семантическому представлению. "
            "Рост на validation согласуется с полезностью этих признаков на текущем корпусе. "
            "Без отдельного парного теста нельзя приписать прирост только устойчивости к опечаткам."
        ),
        "",
        (
            "Validation уже использовалась для предыдущего подбора и теперь используется повторно. "
            "Эти результаты разведочные и могут быть оптимистичными. Test не оценивался. "
            "Прирост не доказывает улучшение на новых гостях. Для следующего независимого подтверждения "
            "нужен новый отложенный набор или заранее согласованная групповая оценка."
        ),
        "",
        (
            "Действующая модель, архив и предыдущий selected_configs.json не заменялись. "
            "Экспериментальные классификаторы сохранены отдельно в artifacts/intent_semantic/validation_followup. "
            "Они содержат конфигурацию, классификатор и при необходимости векторизатор, "
            "но не являются новым автономным релизом сервиса."
        ),
        "",
        (
            "Проверки неизменности данных и предыдущего выбора находятся в integrity.json, "
            "протокол и версии в protocol.json. Время в таблице относится к обучению и "
            "предсказанию классификатора по готовым признакам. Полная задержка нового гибрида не измерялась."
        ),
        "",
        "## Повторный запуск",
        "",
        "```bash",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run python scripts/compare_intent_features.py --device cpu",
        "uv run python scripts/report_intent_feature_comparison.py",
        "```",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(comparison[columns].to_string(index=False))


if __name__ == "__main__":
    main()
