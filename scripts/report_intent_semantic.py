"""Generate research figures and a comparison table from measured results."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.ml.datasets import load_splits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/intent_semantic"


def main():
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(OUT / "validation_results.csv")
    selected = json.loads((OUT / "selected_configs.json").read_text())
    finalists = pd.DataFrame(selected["finalists"])
    ax = sns.barplot(finalists, x="stem", y="macro_f1")
    dummy_rows = results[results.algorithm.eq("dummy")]
    if len(dummy_rows):
        ax.axhline(
            dummy_rows.iloc[0].macro_f1, color="gray", linestyle="--", label="Dummy"
        )
        ax.legend()
    ax.tick_params(axis="x", rotation=35)
    ax.set(title="Validation Macro F1", ylabel="Macro F1", xlabel="")
    plt.tight_layout()
    plt.savefig(figs / "validation_f1.png", dpi=150)
    plt.close()
    for encoder, part in results[results.phase.eq("tuning")].groupby("encoder"):
        for algorithm, group in part.groupby("algorithm"):
            if algorithm == "knn":
                continue
            configs = group.parameters.map(lambda s: __import__("ast").literal_eval(s))
            matrix = group.assign(
                C=configs.map(lambda p: p["C"]),
                weight=configs.map(lambda p: str(p["class_weight"])),
            ).pivot_table(index="C", columns="weight", values="macro_f1")
            sns.heatmap(matrix, annot=True, fmt=".3f")
            plt.title(f"{encoder} {algorithm} validation")
            plt.tight_layout()
            plt.savefig(figs / f"{encoder}_{algorithm}_tuning.png", dpi=150)
            plt.close()
    ablations = results[results.phase.eq("ablation")].copy()

    def variant_name(row):
        if row.preprocessing == "raw":
            return "Raw + L2"
        if not row.normalize:
            return "Без L2"
        if pd.notna(row.pca):
            return f"PCA {int(row.pca)}"
        return "Minimal + L2"

    ablations["variant"] = ablations.apply(variant_name, axis=1)
    g = sns.catplot(
        ablations,
        x="variant",
        y="macro_f1",
        hue="algorithm",
        col="encoder",
        kind="bar",
        height=4,
        aspect=1.5,
    )
    g.set_xticklabels(rotation=20)
    if g.legend is not None:
        g.legend.set_bbox_to_anchor((1.06, 0.65))
    g.figure.tight_layout()
    g.figure.savefig(figs / "feature_ablations.png", dpi=150, bbox_inches="tight")
    plt.close(g.figure)
    test_path = OUT / "test_results.csv"
    table = finalists[
        [
            "stem",
            "encoder",
            "algorithm",
            "macro_f1",
            "cpu_latency_p95_ms",
            "artifact_bytes",
        ]
    ].rename(columns={"stem": "model", "macro_f1": "validation_macro_f1"})
    if test_path.exists():
        table = table.merge(
            pd.read_csv(test_path).rename(columns={"macro_f1": "test_macro_f1"}),
            on="model",
            how="left",
        )
    performance = OUT / "performance_cpu.csv"
    if performance.exists():
        table = table.merge(pd.read_csv(performance), on="model", how="left")
    comparison = ROOT / "experiments/intent_comparison.csv"
    if comparison.exists():
        old = pd.read_csv(comparison)
        old = old[~old.model.isin(table.model)]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(comparison, index=False)
    sns.scatterplot(
        finalists,
        x="cpu_latency_p95_ms",
        y="macro_f1",
        hue="encoder",
        style="algorithm",
    )
    plt.title("Validation quality and full-path CPU latency")
    plt.tight_layout()
    plt.savefig(figs / "quality_latency.png", dpi=150)
    plt.close()
    if not test_path.exists():
        return
    winner = selected["winner"]
    errors_path = OUT / winner / "predictions.csv"
    if not errors_path.exists():
        return
    predictions = pd.read_csv(errors_path)
    class_metrics = pd.read_csv(OUT / winner / "class_metrics.csv", index_col=0).loc[
        sorted(predictions.intent.unique())
    ]
    class_metrics.sort_values("f1-score")["f1-score"].plot.barh(figsize=(9, 14))
    plt.title("Test F1 by intent")
    plt.tight_layout()
    plt.savefig(figs / "class_f1.png", dpi=150)
    plt.close()
    matrix = pd.read_csv(OUT / winner / "confusion_matrix.csv", index_col=0)
    off_diagonal = matrix.to_numpy(copy=True)
    np.fill_diagonal(off_diagonal, 0)
    confusion = pd.DataFrame(off_diagonal, index=matrix.index, columns=matrix.columns)
    names = confusion.sum(axis=1).nlargest(15).index
    plt.figure(figsize=(12, 10))
    sns.heatmap(matrix.loc[names, names], annot=True, fmt="d")
    plt.title("Confusion matrix, 15 intents with most errors")
    plt.tight_layout()
    plt.savefig(figs / "confusion.png", dpi=150)
    plt.close()
    train = load_splits("intent")["train"]
    frequency = train.intent.value_counts()
    class_metrics["train_count"] = frequency
    sns.scatterplot(class_metrics, x="train_count", y="f1-score")
    plt.tight_layout()
    plt.savefig(figs / "frequency_f1.png", dpi=150)
    plt.close()
    slices = pd.read_csv(OUT / winner / "slice_metrics.csv")
    sns.barplot(
        slices.assign(slice=slices.field + "=" + slices.value.astype(str)),
        x="slice",
        y="macro_f1",
    )
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(figs / "slices.png", dpi=150)
    plt.close()
    pairs = [
        ("check_hotel_prices", "check_hotel_offers"),
        ("lost_key", "access_problem"),
        ("human_agent", "customer_service"),
    ]
    pair_rows = []
    for a, b in pairs:
        for source, target in ((a, b), (b, a)):
            subset = predictions[
                predictions.intent.eq(source) & predictions.predicted_intent.eq(target)
            ]
            pair_rows.append(
                {
                    "true": source,
                    "predicted": target,
                    "errors": len(subset),
                    "examples": subset.instruction.head(5).tolist(),
                }
            )
    pd.DataFrame(pair_rows).to_csv(OUT / "close_intent_errors.csv", index=False)
    rare = set(frequency[frequency <= frequency.quantile(0.25)].index)
    lengths = train.instruction.str.split().str.len()
    q1, q3 = lengths.quantile([0.25, 0.75])
    from src.ml.semantic_experiments import metrics

    diagnostic = []
    for label, mask in [
        ("rare_train_intents", predictions.intent.isin(rare)),
        ("short", predictions.instruction.str.split().str.len() <= q1),
        ("long", predictions.instruction.str.split().str.len() > q3),
    ]:
        part = predictions[mask]
        if len(part):
            diagnostic.append(
                {
                    "slice": label,
                    "count": len(part),
                    **metrics(part.intent, part.predicted_intent),
                }
            )
    pd.DataFrame(diagnostic).to_csv(OUT / "diagnostic_slices.csv", index=False)
    summary = table.to_string(index=False)
    (OUT / "RESULTS.md").write_text(
        "# Результаты Semantic Intent ML\n\n"
        f"Победитель по validation — `{winner}`.\n\n```text\n{summary}\n```\n\n"
        "Сравнение относится к фиксированному учебному корпусу Refined. "
        "Независимая оценка на реальных гостях не проведена. "
        "Разбор близких намерений находится в close_intent_errors.csv. "
        "Столбцы Macro F1 подвыборок используют общий словарь 61 класса, "
        "поэтому их следует читать вместе с размером и покрытием классов.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
