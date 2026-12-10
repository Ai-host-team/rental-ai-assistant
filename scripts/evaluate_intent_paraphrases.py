"""Evaluate authored diagnostic pairs separately from fixed test metrics."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.ml.contracts import GuestRequest
from src.ml.datasets import ROOT
from src.ml.intent_semantic import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "experiments/intent_semantic/paraphrase_pairs.csv",
    )
    parser.add_argument(
        "--model", type=Path, default=ROOT / "artifacts/intent_semantic/model"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--allow-draft",
        action="store_true",
        help="Exploratory results only, no verified ground truth",
    )
    args = parser.parse_args()
    pairs = pd.read_csv(args.pairs, keep_default_na=False)
    required = {"pair_id", "intent", "original", "paraphrase", "reviewed"}
    if not required <= set(pairs) or pairs.empty or pairs.pair_id.duplicated().any():
        raise ValueError("Invalid pair schema or duplicate IDs")
    reviewed = pairs.reviewed.astype(str).str.lower().isin(["true", "1", "yes"])
    if not reviewed.all() and not args.allow_draft:
        raise ValueError(
            "Pairs require independent review. Use --allow-draft for exploratory diagnostics."
        )
    model = load_model(args.model, args.device)
    for field in ("original", "paraphrase"):
        pairs[f"{field}_prediction"] = [
            p.label
            for p in model.predict_batch([GuestRequest(t) for t in pairs[field]])
        ]
    pairs["both_correct"] = pairs.original_prediction.eq(
        pairs.intent
    ) & pairs.paraphrase_prediction.eq(pairs.intent)
    pairs["consistent"] = pairs.original_prediction.eq(pairs.paraphrase_prediction)
    summary = {
        "pair_count": len(pairs),
        "both_correct_rate": pairs.both_correct.mean(),
        "consistency_rate": pairs.consistent.mean(),
        "independently_reviewed": bool(reviewed.all()),
        "purpose": "exploratory" if not reviewed.all() else "diagnostic",
    }
    pairs.to_csv(args.pairs.parent / "paraphrase_predictions.csv", index=False)
    (args.pairs.parent / "paraphrase_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(summary)


if __name__ == "__main__":
    main()
