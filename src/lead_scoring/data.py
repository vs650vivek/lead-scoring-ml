"""Synthetic B2B lead generator.

Real CRM data is confidential, so this module simulates a realistic lead
table: firmographics, contact seniority, marketing engagement and a
`converted` label whose probability depends on those signals (plus noise,
missing values and messy categories, like real data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAD_SOURCES = ["organic", "paid_search", "linkedin", "referral", "event", "cold_outbound"]
INDUSTRIES = ["saas", "fintech", "healthcare", "manufacturing", "retail", "education"]
COUNTRIES = ["IN", "US", "UK", "DE", "SG", "AE"]
JOB_LEVELS = ["c_level", "vp", "director", "manager", "individual"]

_SOURCE_EFFECT = {"organic": 0.3, "paid_search": 0.0, "linkedin": 0.2, "referral": 1.0,
                  "event": 0.6, "cold_outbound": -0.8}
_INDUSTRY_EFFECT = {"saas": 0.5, "fintech": 0.4, "healthcare": 0.0, "manufacturing": -0.2,
                    "retail": -0.3, "education": -0.5}
_LEVEL_EFFECT = {"c_level": 0.6, "vp": 0.7, "director": 0.5, "manager": 0.1, "individual": -0.6}


def generate_leads(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "lead_source": rng.choice(LEAD_SOURCES, n, p=[0.22, 0.2, 0.18, 0.08, 0.07, 0.25]),
        "industry": rng.choice(INDUSTRIES, n),
        "country": rng.choice(COUNTRIES, n, p=[0.35, 0.3, 0.12, 0.08, 0.08, 0.07]),
        "job_level": rng.choice(JOB_LEVELS, n, p=[0.06, 0.1, 0.18, 0.33, 0.33]),
        "company_employees": np.round(rng.lognormal(mean=5, sigma=1.4, size=n)).astype(int) + 1,
        "email_verified": rng.random(n) < 0.8,
        "website_visits_30d": rng.poisson(3, n),
        "pages_per_visit": np.round(rng.gamma(2.0, 1.5, n), 2),
        "email_opens_30d": rng.poisson(4, n),
        "demo_requested": rng.random(n) < 0.07,
        "days_since_last_activity": rng.integers(0, 120, n),
    })
    df["email_clicks_30d"] = rng.binomial(df["email_opens_30d"], 0.25)

    # true conversion logit
    size = np.log1p(df["company_employees"])
    logit = (
        -3.4
        + df["lead_source"].map(_SOURCE_EFFECT)
        + df["industry"].map(_INDUSTRY_EFFECT)
        + df["job_level"].map(_LEVEL_EFFECT)
        + 0.35 * (size - size.mean()) - 0.08 * (size - size.mean()) ** 2  # mid-market sweet spot
        + 0.6 * df["email_verified"]
        + 0.18 * np.sqrt(df["website_visits_30d"])
        + 0.12 * df["pages_per_visit"].clip(upper=8)
        + 0.25 * df["email_clicks_30d"]
        + 2.0 * df["demo_requested"]
        - 0.02 * df["days_since_last_activity"]
        + rng.normal(0, 0.6, n)
    )
    df["converted"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    # real-world mess: missing values and inconsistent labels
    for col, rate in [("company_employees", 0.06), ("pages_per_visit", 0.04), ("industry", 0.05)]:
        mask = rng.random(n) < rate
        df[col] = df[col].astype("object") if col == "industry" else df[col].astype("float")
        df.loc[mask, col] = np.nan
    messy = rng.random(n) < 0.03
    df.loc[messy, "lead_source"] = df.loc[messy, "lead_source"].str.upper()

    df.insert(0, "lead_id", [f"L{100000 + i}" for i in range(n)])
    return df
