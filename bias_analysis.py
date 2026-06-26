"""
bias_analysis.py
-----------------
Descriptive cross-tabulation + diagnostic (statistical) bias analysis for
the claim settlement audit.

Two layers:
  1. Descriptive  -> crosstab() : counts & row-percentages of POLICY_STATUS
     by any categorical/binned variable.
  2. Diagnostic   -> chi_square_test(), disparate_impact(), logistic_audit()
     : statistical tests that probe WHETHER an observed gap is large enough,
     and significant enough, to flag for human review. None of these
     functions assert intent or causation — they quantify disparity so a
     human investigator can decide what to do with it.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import statsmodels.api as sm

CATEGORICAL_AUDIT_COLS = [
    "PI_GENDER",
    "AGE_GROUP",
    "ZONE_GROUPED",
    "PAYMENT_MODE",
    "EARLY_NON",
    "MEDICAL_NONMED",
    "STATE_GROUPED",
    "OCCUPATION_GROUPED",
    "REASON_GROUPED",
    "OCCUPATION_MISSING",
    "REASON_MISSING",
    "INCOME_ZERO",
]


def crosstab(df: pd.DataFrame, col: str, status_col: str = "POLICY_STATUS_CLEAN"):
    """Counts + row-normalised percentages of status by `col`."""
    counts = pd.crosstab(df[col], df[status_col])
    pct = pd.crosstab(df[col], df[status_col], normalize="index") * 100
    out = counts.join(pct, rsuffix="_PCT")
    out["TOTAL_N"] = counts.sum(axis=1)
    out = out.sort_values("TOTAL_N", ascending=False)
    return out


def chi_square_test(df: pd.DataFrame, col: str, status_col: str = "POLICY_STATUS_CLEAN",
                     min_count: int = 5):
    """Chi-square test of independence between `col` and claim outcome.
    Categories with very low counts are folded together so the test isn't
    distorted by sparse cells."""
    ct = pd.crosstab(df[col], df[status_col])
    small = ct.sum(axis=1) < min_count
    if small.any() and (~small).any():
        folded = ct[small].sum().to_frame().T
        folded.index = ["Other(low-n)"]
        ct = pd.concat([ct[~small], folded])
    if ct.shape[0] < 2:
        return {"variable": col, "chi2": np.nan, "p_value": np.nan, "dof": np.nan, "n": int(ct.values.sum())}
    chi2, p, dof, _ = chi2_contingency(ct)
    return {"variable": col, "chi2": round(chi2, 2), "p_value": p, "dof": dof, "n": int(ct.values.sum())}


def run_all_chi_square(df: pd.DataFrame, cols=None, status_col: str = "POLICY_STATUS_CLEAN"):
    cols = cols or CATEGORICAL_AUDIT_COLS
    rows = [chi_square_test(df, c, status_col) for c in cols]
    res = pd.DataFrame(rows).sort_values("p_value")
    res["significant_at_0.05"] = res["p_value"] < 0.05
    return res


def disparate_impact(df: pd.DataFrame, col: str, favorable_status: str = "Approved",
                      status_col: str = "POLICY_STATUS_CLEAN"):
    """Four-fifths-rule style disparate impact ratio for every level of
    `col` relative to the level with the HIGHEST favorable-outcome rate.
    Ratio < 0.8 is the conventional adverse-impact screening threshold
    (US EEOC four-fifths rule), used here only as a screening heuristic,
    not a legal conclusion."""
    rates = df.groupby(col)[status_col].apply(lambda s: (s == favorable_status).mean())
    n = df.groupby(col).size()
    rates = rates[n >= 5]
    best = rates.max()
    out = pd.DataFrame({
        "favorable_rate_%": (rates * 100).round(1),
        "n": n.reindex(rates.index),
        "disparate_impact_ratio": (rates / best).round(3),
    }).sort_values("disparate_impact_ratio")
    out["flag_below_0.8"] = out["disparate_impact_ratio"] < 0.8
    return out


def logistic_audit(X: pd.DataFrame, y: pd.Series, feature_subset=None):
    """Interpretable logistic regression of repudiation (target=1) on a
    chosen feature subset, returning coefficients, odds ratios and p-values
    so we can see which factors remain associated with repudiation once
    other factors are statistically held constant."""
    if feature_subset is not None:
        X = X[feature_subset]
    Xc = sm.add_constant(X.astype(float))
    model = sm.Logit(y, Xc).fit(disp=0, maxiter=500)
    summary = pd.DataFrame({
        "coef": model.params,
        "odds_ratio": np.exp(model.params),
        "p_value": model.pvalues,
    })
    summary["significant_at_0.05"] = summary["p_value"] < 0.05
    summary = summary.drop(index="const", errors="ignore").sort_values("p_value")
    return summary, model


AUDIT_CATEGORICAL = ["PI_GENDER", "EARLY_NON", "MEDICAL_NONMED", "PAYMENT_MODE"]
AUDIT_NUMERIC = [
    "PI_AGE", "LOG_SUM_ASSURED", "LOG_ANNUAL_INCOME", "INCOME_ZERO",
    "SUM_TO_INCOME_RATIO", "OCCUPATION_MISSING", "REASON_MISSING",
]


def build_audit_table(df: pd.DataFrame):
    """Small, non-redundant feature table (drop_first one-hot) for the
    interpretable multivariate logistic audit — separate from the larger
    one-hot table used to train the black-box ML classifiers."""
    cat = pd.get_dummies(df[AUDIT_CATEGORICAL], drop_first=True)
    num = df[AUDIT_NUMERIC].reset_index(drop=True)
    cat = cat.reset_index(drop=True)
    X = pd.concat([num, cat], axis=1)
    y = df["TARGET"].reset_index(drop=True)
    return X, y, list(X.columns)
