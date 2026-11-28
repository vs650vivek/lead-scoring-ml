"""Business-oriented evaluation: beyond ROC-AUC, how much better than random is the model
at putting converting leads at the top of an SDR's call list?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def lift_table(y_true, y_score, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(y_score)})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * bins // len(df)) + 1
    base_rate = df["y"].mean()
    table = df.groupby("decile").agg(
        leads=("y", "size"),
        conversions=("y", "sum"),
        avg_score=("score", "mean"),
    )
    table["conversion_rate"] = table["conversions"] / table["leads"]
    table["lift"] = table["conversion_rate"] / base_rate
    table["cumulative_capture"] = table["conversions"].cumsum() / table["conversions"].sum()
    return table.round(3).reset_index()


def precision_at_k(y_true, y_score, k: float = 0.1) -> float:
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    top = np.argsort(-y_score)[: max(1, int(len(y_score) * k))]
    return float(y_true[top].mean())


def evaluate(y_true, y_score) -> dict:
    lifts = lift_table(y_true, y_score)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, y_score)), 4),
        "base_rate": round(float(np.mean(y_true)), 4),
        "precision_at_top10pct": round(precision_at_k(y_true, y_score, 0.1), 4),
        "lift_top_decile": float(lifts.loc[0, "lift"]),
        "capture_top_30pct": float(lifts.loc[2, "cumulative_capture"]),
    }
