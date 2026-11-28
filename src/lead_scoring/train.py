"""Train, compare and save a lead scoring model.

    python -m lead_scoring.train --rows 20000 --out artifacts/

Compares a Logistic Regression baseline with a Histogram Gradient Boosting
model using stratified 5-fold cross-validation, picks the best by ROC-AUC,
calibrates probabilities, evaluates on a held-out test set and writes:

    artifacts/model.joblib      fitted sklearn pipeline (preprocessing + model)
    artifacts/metrics.json      CV + test metrics
    artifacts/lift_table.csv    decile lift table
    artifacts/feature_importance.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from lead_scoring import __version__
from lead_scoring.data import generate_leads
from lead_scoring.evaluate import evaluate, lift_table
from lead_scoring.features import FEATURES, build_preprocessor

log = logging.getLogger(__name__)
TARGET = "converted"


def candidates(seed: int) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=300, max_leaf_nodes=24, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15, random_state=seed,
            )),
        ]),
    }


def _maybe_log_mlflow(params: dict, metrics: dict, out: Path) -> None:
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
    except ImportError:
        log.warning("MLFLOW_TRACKING_URI set but mlflow is not installed; skipping")
        return
    with mlflow.start_run(run_name="lead-scoring"):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifacts(str(out))


def train(df: pd.DataFrame, out: Path, seed: int = 42, cv_folds: int = 5) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_scores = {}
    for name, pipe in candidates(seed).items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = {"mean": round(scores.mean(), 4), "std": round(scores.std(), 4)}
        log.info("CV ROC-AUC %-24s %.4f ± %.4f", name, scores.mean(), scores.std())

    best_name = max(cv_scores, key=lambda k: cv_scores[k]["mean"])
    log.info("Best model: %s", best_name)

    model = CalibratedClassifierCV(candidates(seed)[best_name], method="isotonic", cv=3)
    model.fit(X_train, y_train)
    test_scores = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_version": __version__,
        "best_model": best_name,
        "cv_roc_auc": cv_scores,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test": evaluate(y_test, test_scores),
    }

    imp = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=-1
    )
    importance = (
        pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean,
                      "std": imp.importances_std})
        .sort_values("importance", ascending=False)
        .round(4)
    )

    joblib.dump({"model": model, "features": FEATURES, "version": __version__},
                out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lift_table(y_test, test_scores).to_csv(out / "lift_table.csv", index=False)
    importance.to_csv(out / "feature_importance.csv", index=False)

    _maybe_log_mlflow({"best_model": best_name, "rows": len(df), "seed": seed},
                      metrics["test"], out)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the lead scoring model")
    parser.add_argument("--rows", type=int, default=20_000, help="synthetic rows to generate")
    parser.add_argument("--data", help="optional CSV with real leads instead of synthetic data")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = pd.read_csv(args.data) if args.data else generate_leads(args.rows, args.seed)
    metrics = train(df, Path(args.out), args.seed)
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
