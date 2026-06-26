"""
data_processing.py
-------------------
Loading, cleaning and feature engineering for the life-insurance death-claim
settlement dataset used in the claim settlement bias audit.

All functions are pure (no Streamlit calls) so they can be unit-tested or
reused outside the dashboard.
"""

import re
import numpy as np
import pandas as pd

RAW_NUMERIC_COLS = ["SUM_ASSURED", "PI_ANNUAL_INCOME"]

# Zone labels that are the same zone written with inconsistent
# capitalisation / spacing in the source extract. Sub-zone numbers
# (e.g. "EAST 1" vs "EAST 2") are treated as genuinely distinct zones
# and left untouched.
ZONE_CASE_FIXES = {
    "south": "South",
    "south 1": "South 1",
    "south 2": "South 2",
    "west": "West",
}

AGE_BINS = [0, 18, 30, 45, 60, 75, 200]
AGE_LABELS = ["<18", "18-29", "30-44", "45-59", "60-74", "75+"]


def _clean_money(series: pd.Series) -> pd.Series:
    """Convert '1,234,567'-style strings to floats."""
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan})
        .astype(float)
    )


def _top_n_group(series: pd.Series, n: int, other_label: str = "Other") -> pd.Series:
    """Collapse a high-cardinality categorical column to its top-n most
    frequent levels, bucketing everything else into `other_label`."""
    top = series.value_counts().nlargest(n).index
    return series.where(series.isin(top), other_label)


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Type-fixes and light cleaning only — no feature engineering yet."""
    df = df.copy()

    for col in RAW_NUMERIC_COLS:
        df[col] = _clean_money(df[col])

    # Normalise obviously-duplicated zone labels (case/whitespace only).
    df["ZONE"] = df["ZONE"].astype(str).str.strip()
    df["ZONE"] = df["ZONE"].apply(
        lambda z: ZONE_CASE_FIXES.get(z.lower(), z)
    )

    df["PI_GENDER"] = df["PI_GENDER"].astype(str).str.strip().str.upper()
    df["MEDICAL_NONMED"] = df["MEDICAL_NONMED"].astype(str).str.strip()
    df["EARLY_NON"] = df["EARLY_NON"].astype(str).str.strip()
    df["PAYMENT_MODE"] = df["PAYMENT_MODE"].astype(str).str.strip()
    df["PI_STATE"] = df["PI_STATE"].astype(str).str.strip()

    # Missingness flags captured BEFORE imputation — these turn out to be
    # informative predictors in their own right (see FINDINGS.md).
    df["OCCUPATION_MISSING"] = df["PI_OCCUPATION"].isna().astype(int)
    df["REASON_MISSING"] = df["REASON_FOR_CLAIM"].isna().astype(int)

    df["PI_OCCUPATION"] = df["PI_OCCUPATION"].fillna("Unknown").astype(str).str.strip()
    df["REASON_FOR_CLAIM"] = df["REASON_FOR_CLAIM"].fillna("Not Specified").astype(str).str.strip()

    df["TARGET"] = (df["POLICY_STATUS"].str.strip() == "Repudiate Death").astype(int)
    df["POLICY_STATUS_CLEAN"] = np.where(
        df["TARGET"] == 1, "Repudiated", "Approved"
    )

    return df


def engineer_features(df: pd.DataFrame, occ_top_n: int = 15,
                       state_top_n: int = 15, reason_top_n: int = 12) -> pd.DataFrame:
    """Adds engineered features on top of `clean_data` output."""
    df = df.copy()

    df["AGE_GROUP"] = pd.cut(df["PI_AGE"], bins=AGE_BINS, labels=AGE_LABELS, right=False)

    df["INCOME_ZERO"] = (df["PI_ANNUAL_INCOME"] == 0).astype(int)

    # Over-insurance proxy: how many years of declared income the sum
    # assured represents. +1 avoids divide-by-zero; capped to tame outliers.
    ratio = df["SUM_ASSURED"] / (df["PI_ANNUAL_INCOME"] + 1)
    df["SUM_TO_INCOME_RATIO"] = ratio.clip(upper=ratio.quantile(0.99))

    df["LOG_SUM_ASSURED"] = np.log1p(df["SUM_ASSURED"])
    df["LOG_ANNUAL_INCOME"] = np.log1p(df["PI_ANNUAL_INCOME"])

    df["OCCUPATION_GROUPED"] = _top_n_group(df["PI_OCCUPATION"], occ_top_n)
    df["STATE_GROUPED"] = _top_n_group(df["PI_STATE"], state_top_n)
    df["ZONE_GROUPED"] = _top_n_group(df["ZONE"], 20)
    df["REASON_GROUPED"] = _top_n_group(df["REASON_FOR_CLAIM"], reason_top_n)

    return df


def full_pipeline(path: str) -> pd.DataFrame:
    return engineer_features(clean_data(load_raw(path)))


# Columns fed into the ML models. Deliberately INCLUDES protected /
# sensitive attributes (gender, age, state, zone) because the audit's
# purpose is to measure whether — and how much — those attributes drive
# the settlement decision, not to hide that signal from the model.
MODEL_FEATURES_CATEGORICAL = [
    "PI_GENDER",
    "AGE_GROUP",
    "ZONE_GROUPED",
    "PAYMENT_MODE",
    "EARLY_NON",
    "MEDICAL_NONMED",
    "STATE_GROUPED",
    "OCCUPATION_GROUPED",
    "REASON_GROUPED",
]

MODEL_FEATURES_NUMERIC = [
    "PI_AGE",
    "LOG_SUM_ASSURED",
    "LOG_ANNUAL_INCOME",
    "SUM_TO_INCOME_RATIO",
    "INCOME_ZERO",
    "OCCUPATION_MISSING",
    "REASON_MISSING",
]


def build_model_table(df: pd.DataFrame):
    """Returns (X, y, feature_names) ready for encoding."""
    cat = pd.get_dummies(df[MODEL_FEATURES_CATEGORICAL], drop_first=False)
    num = df[MODEL_FEATURES_NUMERIC].reset_index(drop=True)
    cat = cat.reset_index(drop=True)
    X = pd.concat([num, cat], axis=1)
    y = df["TARGET"].reset_index(drop=True)
    return X, y, list(X.columns)
