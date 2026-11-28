"""Feature engineering + preprocessing, packaged as a single sklearn Pipeline step.

Keeping all of this inside the pipeline means the exact same transformations
run at training time and at serving time (no training/serving skew).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = ["lead_source", "industry", "country", "job_level"]
NUMERIC = [
    "company_employees", "website_visits_30d", "pages_per_visit", "email_opens_30d",
    "email_clicks_30d", "days_since_last_activity",
]
BOOLEAN = ["email_verified", "demo_requested"]
ENGINEERED = ["log_employees", "click_rate", "engagement_index", "is_recent"]

FEATURES = CATEGORICAL + NUMERIC + BOOLEAN


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CATEGORICAL:
        out[col] = out[col].astype("object").where(out[col].notna(), None)
        out[col] = out[col].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
    for col in BOOLEAN:
        out[col] = out[col].astype(float)
    out["log_employees"] = np.log1p(out["company_employees"].astype(float))
    out["click_rate"] = out["email_clicks_30d"] / out["email_opens_30d"].replace(0, np.nan)
    out["click_rate"] = out["click_rate"].fillna(0.0)
    out["engagement_index"] = (
        np.sqrt(out["website_visits_30d"]) * out["pages_per_visit"].fillna(0).clip(upper=10)
        + 2 * out["email_clicks_30d"]
    )
    out["is_recent"] = (out["days_since_last_activity"] <= 14).astype(float)
    return out


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    columns = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC + ENGINEERED),
            ("bool", SimpleImputer(strategy="most_frequent"), BOOLEAN),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
            ]), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("engineer", FunctionTransformer(engineer, validate=False)),
        ("columns", columns),
    ])
