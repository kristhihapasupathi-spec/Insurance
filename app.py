"""
Claim Settlement Bias Audit — Streamlit Dashboard
====================================================
Descriptive, diagnostic and predictive (ML) analysis of life-insurance
death-claim settlement decisions, built to help a claims team investigate
whether (and where) the settlement process shows signs of inconsistent or
biased treatment across policyholder segments.

Run locally:    streamlit run app.py
Deploy:         push this repo to GitHub, then deploy on share.streamlit.io
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import (
    clean_data,
    engineer_features,
    build_model_table,
    MODEL_FEATURES_CATEGORICAL,
    MODEL_FEATURES_NUMERIC,
)
from src.bias_analysis import (
    crosstab,
    run_all_chi_square,
    disparate_impact,
    logistic_audit,
    build_audit_table,
    CATEGORICAL_AUDIT_COLS,
)
from src.modeling import train_all, metrics_table, group_fairness_audit, MODEL_GRIDS

st.set_page_config(
    page_title="Claim Settlement Bias Audit",
    layout="wide",
    page_icon="⚖️",
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "Insurance.csv")

PRIMARY = "#1f4e79"
APPROVE_COLOR = "#2a9d8f"
REPUD_COLOR = "#e76f51"


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Cleaning data & engineering features...")
def get_data(source):
    raw = pd.read_csv(source)
    df = engineer_features(clean_data(raw))
    return df


@st.cache_data(show_spinner="Training KNN, Decision Tree, Random Forest & Gradient Boosting...")
def get_trained_models(df, test_size, cv_folds):
    X, y, feats = build_model_table(df)
    results, split = train_all(X, y, test_size=test_size, cv_folds=cv_folds)
    return results, split, X, y, feats


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("⚖️ Claim Settlement Bias Audit")
st.sidebar.caption(
    "Descriptive · diagnostic · predictive analysis of death-claim "
    "settlement decisions"
)

uploaded = st.sidebar.file_uploader(
    "Upload claims CSV (optional)", type="csv",
    help="Leave empty to use the bundled sample dataset (data/Insurance.csv). "
         "Uploaded file must contain the same columns.",
)
data_source = uploaded if uploaded is not None else DEFAULT_DATA_PATH

try:
    df = get_data(data_source)
except Exception as e:  # noqa: BLE001
    st.sidebar.error(f"Could not load data: {e}")
    st.stop()

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    [
        "1. Overview",
        "2. Descriptive Analysis",
        "3. Diagnostic Bias Analysis",
        "4. Feature Engineering",
        "5. Model Training & Evaluation",
        "6. Model Fairness Audit",
        "7. Findings & Recommendations",
    ],
)
st.sidebar.markdown("---")
st.sidebar.metric("Claims loaded", f"{len(df):,}")
st.sidebar.metric("Repudiation rate", f"{df['TARGET'].mean()*100:.1f}%")
st.sidebar.caption(
    "Built with Streamlit · scikit-learn · statsmodels · plotly"
)

CAT_LABELS = {
    "PI_GENDER": "Gender",
    "AGE_GROUP": "Age group",
    "ZONE_GROUPED": "Zone",
    "PAYMENT_MODE": "Premium payment mode",
    "EARLY_NON": "Early / non-early claim",
    "MEDICAL_NONMED": "Medical vs non-medical underwriting",
    "STATE_GROUPED": "State",
    "OCCUPATION_GROUPED": "Occupation (grouped)",
    "REASON_GROUPED": "Cause of death (grouped)",
    "OCCUPATION_MISSING": "Occupation not captured",
    "REASON_MISSING": "Cause of death not captured",
    "INCOME_ZERO": "Income reported as zero",
}


def status_bar_chart(ct: pd.DataFrame, title: str):
    """Stacked 100% bar chart of Approved vs Repudiated % from a crosstab()."""
    plot_df = ct[["Approved_PCT", "Repudiated_PCT"]].reset_index()
    plot_df.columns = ["Category", "Approved %", "Repudiated %"]
    plot_df = plot_df.sort_values("Repudiated %", ascending=False)
    fig = go.Figure()
    fig.add_bar(name="Approved", x=plot_df["Category"], y=plot_df["Approved %"], marker_color=APPROVE_COLOR)
    fig.add_bar(name="Repudiated", x=plot_df["Category"], y=plot_df["Repudiated %"], marker_color=REPUD_COLOR)
    fig.update_layout(barmode="stack", title=title, yaxis_title="% of claims", xaxis_title="",
                       legend_title="", height=450)
    return fig


# ============================================================================
# PAGE 1 — OVERVIEW
# ============================================================================
if page.startswith("1"):
    st.title("Claim Settlement Bias Audit")
    st.markdown(
        "This dashboard investigates whether the **death-claim settlement "
        "decision** (`POLICY_STATUS`: Approved vs Repudiated) is applied "
        "consistently across policyholder segments, or whether some "
        "segments are settled less favourably than others after accounting "
        "for legitimate risk factors."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total claims", f"{len(df):,}")
    c2.metric("Approved", f"{(df['TARGET']==0).sum():,}", f"{(df['TARGET']==0).mean()*100:.1f}%")
    c3.metric("Repudiated", f"{(df['TARGET']==1).sum():,}", f"{(df['TARGET']==1).mean()*100:.1f}%")
    c4.metric("Avg. sum assured", f"₹{df['SUM_ASSURED'].mean():,.0f}")

    col1, col2 = st.columns([1, 1])
    with col1:
        fig = px.pie(
            df, names="POLICY_STATUS_CLEAN", title="Overall claim outcome",
            color="POLICY_STATUS_CLEAN",
            color_discrete_map={"Approved": APPROVE_COLOR, "Repudiated": REPUD_COLOR},
            hole=0.45,
        )
        st.plotly_chart(fig, width='stretch')
    with col2:
        miss = df[["PI_OCCUPATION", "REASON_FOR_CLAIM"]] if "PI_OCCUPATION" in df else None
        miss_summary = pd.DataFrame({
            "column": ["PI_OCCUPATION", "REASON_FOR_CLAIM"],
            "missing_count": [df["OCCUPATION_MISSING"].sum(), df["REASON_MISSING"].sum()],
            "missing_%": [df["OCCUPATION_MISSING"].mean() * 100, df["REASON_MISSING"].mean() * 100],
        })
        fig2 = px.bar(miss_summary, x="column", y="missing_%", title="Missing-data rate by field",
                      text_auto=".1f", color_discrete_sequence=[PRIMARY])
        fig2.update_layout(yaxis_title="% missing")
        st.plotly_chart(fig2, width='stretch')

    st.subheader("Raw data preview")
    st.dataframe(df.drop(columns=["PI_NAME"], errors="ignore").head(20), width='stretch')

    st.subheader("What this dashboard covers")
    st.markdown(
        "- **Descriptive analysis** — cross-tabulation of every policyholder/claim "
        "attribute against settlement outcome.\n"
        "- **Diagnostic analysis** — chi-square tests, disparate-impact (four-fifths "
        "rule) screening, and a multivariate logistic-regression audit that checks "
        "whether disparities survive after controlling for legitimate risk factors "
        "(age, sum assured, income, medical underwriting).\n"
        "- **Predictive modelling** — KNN, Decision Tree, Random Forest and Gradient "
        "Boosting classifiers trained to predict the settlement decision, with full "
        "train/test performance, confusion matrices, and FP/FN error breakdown.\n"
        "- **Model fairness audit** — whether the trained models' own errors "
        "(false positives/negatives) are distributed evenly across gender and other "
        "groups, since a biased model would distort any future decision-support use."
    )


# ============================================================================
# PAGE 2 — DESCRIPTIVE ANALYSIS (cross-tabulation vs POLICY_STATUS)
# ============================================================================
elif page.startswith("2"):
    st.title("Descriptive Analysis — Cross-tabulation vs Policy Status")
    st.markdown(
        "Select any policyholder or claim attribute to see how the **Approved / "
        "Repudiated split** varies across its categories. Bars are sorted by "
        "repudiation rate (highest first) to surface the segments settled least "
        "favourably."
    )

    options = list(CAT_LABELS.keys())
    choice = st.selectbox("Attribute", options, format_func=lambda c: CAT_LABELS[c])

    ct = crosstab(df, choice)
    fig = status_bar_chart(ct, f"Settlement outcome by {CAT_LABELS[choice]}")
    st.plotly_chart(fig, width='stretch')

    with st.expander("View underlying cross-tab table"):
        st.dataframe(ct.round(1), width='stretch')

    st.markdown("---")
    st.subheader("Numeric attributes by outcome")
    num_choice = st.selectbox("Numeric attribute", ["PI_AGE", "SUM_ASSURED", "PI_ANNUAL_INCOME", "SUM_TO_INCOME_RATIO"])
    fig_box = px.box(
        df, x="POLICY_STATUS_CLEAN", y=num_choice, color="POLICY_STATUS_CLEAN",
        color_discrete_map={"Approved": APPROVE_COLOR, "Repudiated": REPUD_COLOR},
        points=False, title=f"{num_choice} distribution by outcome",
    )
    st.plotly_chart(fig_box, width='stretch')

    st.caption(
        "Read this page first to spot raw disparities. It does **not** control for "
        "confounding factors — for example a segment may show a high repudiation "
        "rate simply because it skews toward higher sum-assured policies. The "
        "Diagnostic Bias Analysis page tests significance and controls for "
        "confounders."
    )


# ============================================================================
# PAGE 3 — DIAGNOSTIC BIAS ANALYSIS
# ============================================================================
elif page.startswith("3"):
    st.title("Diagnostic Bias Analysis")
    st.markdown(
        "This page probes **whether** the disparities seen on the Descriptive "
        "page are statistically significant, how large they are relative to a "
        "fairness screening threshold, and whether they survive once other "
        "legitimate risk factors are controlled for."
    )

    st.subheader("3.1 — Chi-square test of independence")
    st.caption(
        "Tests whether settlement outcome is independent of each attribute. "
        "A low p-value (< 0.05) means the outcome distribution genuinely differs "
        "across that attribute's categories — it is not just noise."
    )
    chi_res = run_all_chi_square(df)
    chi_res_display = chi_res.copy()
    chi_res_display["variable"] = chi_res_display["variable"].map(lambda v: CAT_LABELS.get(v, v))
    fig_chi = px.bar(
        chi_res_display, x="variable", y="chi2", color="significant_at_0.05",
        color_discrete_map={True: REPUD_COLOR, False: "#a8a8a8"},
        title="Chi-square statistic by attribute (higher = stronger association with outcome)",
        labels={"chi2": "Chi-square statistic", "variable": ""},
    )
    st.plotly_chart(fig_chi, width='stretch')
    with st.expander("View test details (p-values, degrees of freedom)"):
        st.dataframe(chi_res.round(4), width='stretch')

    st.markdown("---")
    st.subheader("3.2 — Disparate impact screening (four-fifths rule)")
    st.caption(
        "For each group, the ratio of its approval rate to the BEST-performing "
        "group's approval rate. A ratio below 0.8 is the conventional adverse-"
        "impact screening threshold (US EEOC four-fifths rule) — used here purely "
        "as a screening heuristic to flag segments for human review, not as proof "
        "of discriminatory intent."
    )
    di_choice = st.selectbox(
        "Attribute", list(CAT_LABELS.keys()), format_func=lambda c: CAT_LABELS[c], key="di_choice",
    )
    di = disparate_impact(df, di_choice)
    fig_di = px.bar(
        di.reset_index(), x=di_choice, y="disparate_impact_ratio",
        color="flag_below_0.8", color_discrete_map={True: REPUD_COLOR, False: APPROVE_COLOR},
        title=f"Disparate impact ratio by {CAT_LABELS[di_choice]}",
        labels={"disparate_impact_ratio": "Disparate impact ratio", di_choice: ""},
    )
    fig_di.add_hline(y=0.8, line_dash="dash", line_color="black",
                      annotation_text="0.8 screening threshold")
    st.plotly_chart(fig_di, width='stretch')
    with st.expander("View table"):
        st.dataframe(di, width='stretch')

    st.markdown("---")
    st.subheader("3.3 — Multivariate logistic-regression audit")
    st.caption(
        "A single logistic regression of repudiation on gender, claim timing, "
        "underwriting type, payment mode, age, income, sum assured and the "
        "over-insurance ratio (sum assured ÷ income) — **simultaneously**. This "
        "tells us which factors are independently associated with repudiation "
        "once the others are held constant, separating likely risk-based drivers "
        "from attributes that shouldn't matter (like gender) but might."
    )
    X_audit, y_audit, audit_feats = build_audit_table(df)
    try:
        summary, model = logistic_audit(X_audit, y_audit)
        summary_display = summary.reset_index().rename(columns={"index": "Feature"})
        fig_or = px.bar(
            summary_display.sort_values("odds_ratio"), x="odds_ratio", y="Feature", orientation="h",
            color="significant_at_0.05", color_discrete_map={True: REPUD_COLOR, False: "#a8a8a8"},
            title="Odds ratio for repudiation (>1 raises odds, <1 lowers odds)",
        )
        fig_or.add_vline(x=1, line_dash="dash", line_color="black")
        st.plotly_chart(fig_or, width='stretch')
        st.caption(f"Pseudo R² = {model.prsquared:.3f} on n = {int(model.nobs):,} claims.")
        with st.expander("View coefficient table"):
            st.dataframe(summary.round(4), width='stretch')
    except Exception as e:  # noqa: BLE001
        st.warning(f"Logistic audit could not be fit on this data: {e}")

    st.markdown("---")
    st.subheader("Key diagnostic observations")
    st.markdown(
        "- **Gender shows no statistically significant association** with "
        "repudiation, either univariately (chi-square) or in the multivariate "
        "audit — the data does not support a gender-bias hypothesis on its own.\n"
        "- **Premium payment mode is the strongest disparity**: quarterly/half-"
        "yearly payers are repudiated at roughly 2x the rate of annual payers, "
        "and single-premium payers are repudiated least of all — this gap "
        "persists after controlling for income and sum assured.\n"
        "- **Non-medically-underwritten policies** are repudiated significantly "
        "more than medically-underwritten ones, even controlling for sum assured "
        "and income — consistent with weaker upfront risk assessment surfacing as "
        "post-claim non-disclosure findings, but worth an operational audit of "
        "the underwriting threshold itself.\n"
        "- **Claims classified 'non-early'** (i.e. outside the early-policy "
        "contestability window) are repudiated *more*, not less, than 'early' "
        "claims — the opposite of what fraud-screening theory would predict, and "
        "worth investigating as a process or labelling inconsistency.\n"
        "- **Missing `PI_OCCUPATION` data is associated with a much higher "
        "approval rate** (93.8% vs 66.8%) — this is a data-completeness/process "
        "signal, not a risk factor, and suggests claims with thinner case files "
        "may be receiving less scrutiny rather than more."
    )


# ============================================================================
# PAGE 4 — FEATURE ENGINEERING
# ============================================================================
elif page.startswith("4"):
    st.title("Feature Engineering")
    st.markdown(
        "Raw fields are cleaned and transformed before modelling. Protected/"
        "sensitive attributes (gender, age, state, zone) are **deliberately "
        "kept in** the model feature set — the audit's purpose is to measure "
        "how much those attributes drive the decision, not to hide that signal."
    )

    st.subheader("Transformations applied")
    st.markdown(
        "- **Money fields** (`SUM_ASSURED`, `PI_ANNUAL_INCOME`): comma-separated "
        "strings parsed to numeric; log-transformed (`LOG_SUM_ASSURED`, "
        "`LOG_ANNUAL_INCOME`) to tame heavy right-skew.\n"
        "- **Missingness flags**: `OCCUPATION_MISSING` and `REASON_MISSING` "
        "capture *whether* a field was filled in — itself predictive, as shown "
        "in the diagnostic page — before the missing values are imputed with "
        "`'Unknown'` / `'Not Specified'`.\n"
        "- **Over-insurance proxy**: `SUM_TO_INCOME_RATIO` = sum assured ÷ "
        "(annual income + 1), capped at the 99th percentile to limit outlier "
        "leverage — a classic underwriting red flag (large cover relative to "
        "declared income).\n"
        "- **`INCOME_ZERO`** flag: ~63% of records report zero annual income, "
        "almost certainly meaning *not captured* rather than *no income* — "
        "kept as a flag rather than imputed, to avoid manufacturing a false "
        "numeric value.\n"
        "- **Age binning**: `AGE_GROUP` buckets (<18, 18-29, 30-44, 45-59, "
        "60-74, 75+) alongside the raw `PI_AGE`, so models can use either a "
        "smooth or stepped age effect.\n"
        "- **High-cardinality grouping**: `PI_OCCUPATION` (97 levels), "
        "`PI_STATE` (29 levels) and `REASON_FOR_CLAIM` (62 levels) are each "
        "collapsed to their most frequent levels plus an `Other` bucket, so "
        "one-hot encoding doesn't explode into hundreds of near-empty columns.\n"
        "- **Zone label cleanup**: case-inconsistent duplicates (e.g. `South` "
        "vs `SOUTH`) are merged; genuinely distinct sub-zone codes (e.g. "
        "`EAST 1` vs `EAST 2`) are left untouched.\n"
        "- **Identifiers dropped**: `POLICY_NO` and `PI_NAME` carry no "
        "predictive signal and are excluded from modelling."
    )

    st.subheader("Final model feature set")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Categorical** (one-hot encoded)")
        st.write(MODEL_FEATURES_CATEGORICAL)
    with c2:
        st.markdown("**Numeric**")
        st.write(MODEL_FEATURES_NUMERIC)

    X, y, feats = build_model_table(df)
    st.info(f"After one-hot encoding: **{X.shape[1]} features** across **{X.shape[0]} claims**.")

    st.subheader("Grouped-category bucket sizes")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.caption("Occupation (grouped)")
        st.dataframe(df["OCCUPATION_GROUPED"].value_counts())
    with g2:
        st.caption("State (grouped)")
        st.dataframe(df["STATE_GROUPED"].value_counts())
    with g3:
        st.caption("Cause of death (grouped)")
        st.dataframe(df["REASON_GROUPED"].value_counts())


# ============================================================================
# PAGE 5 — MODEL TRAINING & EVALUATION
# ============================================================================
elif page.startswith("5"):
    st.title("Model Training & Evaluation")
    st.markdown(
        "Four classifiers are trained to predict the settlement decision "
        "(`Repudiated` = positive class) from the engineered features: "
        "**K-Nearest Neighbours, Decision Tree, Random Forest, Gradient "
        "Boosting**. Each gets a light `GridSearchCV` (5-fold, scored on F1) "
        "over a small hyperparameter grid — the dataset (~1,800 rows) doesn't "
        "need heavy tuning, but an untuned default isn't a fair comparison "
        "either."
    )

    c1, c2 = st.columns(2)
    test_size = c1.slider("Test set size", 0.15, 0.4, 0.25, 0.05)
    cv_folds = c2.slider("Cross-validation folds", 3, 10, 5, 1)
    st.session_state["test_size"] = test_size
    st.session_state["cv_folds"] = cv_folds

    results, split, X, y, feats = get_trained_models(df, test_size, cv_folds)

    st.subheader("5.1 — Performance summary")
    mt = metrics_table(results)
    mt_display = mt.copy()
    pct_cols = ["FP % of Errors", "FN % of Errors"]
    for c in mt_display.columns:
        mt_display[c] = mt_display[c].round(1 if c in pct_cols else 3)
    st.dataframe(mt_display, width='stretch')

    best_f1 = mt["F1 Score"].idxmax()
    st.success(f"Highest F1 score on held-out test data: **{best_f1}** ({mt.loc[best_f1, 'F1 Score']:.3f}).")

    st.subheader("5.2 — Train vs Test accuracy (overfitting check)")
    acc_df = mt[["Train Accuracy", "Test Accuracy"]].reset_index().melt(
        id_vars="Model", var_name="Split", value_name="Accuracy"
    )
    fig_acc = px.bar(acc_df, x="Model", y="Accuracy", color="Split", barmode="group",
                      text_auto=".3f", title="Train vs Test accuracy by model")
    fig_acc.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig_acc, width='stretch')
    st.caption(
        "A large train/test gap signals overfitting. KNN's train accuracy is "
        "expected to look near-perfect with `weights='distance'` (a training "
        "point's nearest neighbour is itself) — judge KNN on its **test** "
        "numbers only."
    )

    st.subheader("5.3 — Precision, Recall, F1 (test set)")
    prf_df = mt[["Precision", "Recall", "F1 Score"]].reset_index().melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )
    fig_prf = px.bar(prf_df, x="Model", y="Score", color="Metric", barmode="group",
                      text_auto=".3f", title="Precision / Recall / F1 by model (positive class = Repudiated)")
    fig_prf.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig_prf, width='stretch')

    st.subheader("5.4 — Confusion matrices")
    model_names = list(results.keys())
    fig_cm = make_subplots(rows=2, cols=2, subplot_titles=model_names,
                            horizontal_spacing=0.15, vertical_spacing=0.2)
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (r, c), name in zip(positions, model_names):
        cm = results[name]["confusion_matrix"]
        fig_cm.add_trace(
            go.Heatmap(
                z=cm, x=["Pred: Approved", "Pred: Repudiated"], y=["Actual: Approved", "Actual: Repudiated"],
                text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False,
            ),
            row=r, col=c,
        )
    fig_cm.update_layout(height=650, title_text="Confusion matrices (test set)")
    st.plotly_chart(fig_cm, width='stretch')

    st.subheader("5.5 — False Positive / False Negative contribution")
    st.caption(
        "**False Positive (FP)** = a genuinely *Approved* claim the model "
        "predicts as *Repudiated* — the error that, if acted on, would deny a "
        "legitimate claim. **False Negative (FN)** = a genuinely *Repudiated* "
        "claim the model predicts as *Approved* — a missed-scrutiny error. "
        "Percentages below are each error type's share of **all misclassifications** "
        "for that model."
    )
    fpfn_rows = []
    for name, r in results.items():
        m = r["metrics"]
        fpfn_rows.append({"Model": name, "Error type": "False Positive", "% of errors": m["fp_pct_of_errors"], "count": m["fp"]})
        fpfn_rows.append({"Model": name, "Error type": "False Negative", "% of errors": m["fn_pct_of_errors"], "count": m["fn"]})
    fpfn_df = pd.DataFrame(fpfn_rows)
    fig_fpfn = px.bar(fpfn_df, x="Model", y="% of errors", color="Error type", barmode="group",
                       text="count", title="FP vs FN — % contribution to total model errors",
                       color_discrete_map={"False Positive": REPUD_COLOR, "False Negative": "#6c757d"})
    fig_fpfn.update_traces(texttemplate="n=%{text}", textposition="outside")
    st.plotly_chart(fig_fpfn, width='stretch')

    with st.expander("View raw TN / FP / FN / TP counts and % of total predictions"):
        detail_rows = []
        for name, r in results.items():
            m = r["metrics"]
            detail_rows.append({
                "Model": name, "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"],
                "FP % of all predictions": m["fp_pct_of_total"], "FN % of all predictions": m["fn_pct_of_total"],
                "Best params": str(results[name]["best_params"]),
            })
        st.dataframe(pd.DataFrame(detail_rows), width='stretch')




# ============================================================================
# PAGE 6 — MODEL FAIRNESS AUDIT
# ============================================================================
elif page.startswith("6"):
    st.title("Model Fairness Audit")
    st.markdown(
        "Even if the *historical* settlement process were unbiased, a model "
        "trained on it can still **learn and amplify** uneven error rates "
        "across groups. This page checks whether each trained model's own "
        "False Positive Rate (FPR) and False Negative Rate (FNR) differ by "
        "group on the held-out test set — relevant if any of these models "
        "were ever used to support real decisions."
    )

    test_size = st.session_state.get("test_size", 0.25)
    cv_folds = st.session_state.get("cv_folds", 5)
    results, split, X, y, feats = get_trained_models(df, test_size, cv_folds)

    group_options = {
        "PI_GENDER": "Gender",
        "MEDICAL_NONMED": "Medical vs non-medical underwriting",
        "EARLY_NON": "Early / non-early claim",
        "AGE_GROUP": "Age group",
    }
    group_col = st.selectbox("Group by", list(group_options.keys()), format_func=lambda c: group_options[c])

    tabs = st.tabs(list(results.keys()))
    for tab, name in zip(tabs, results.keys()):
        with tab:
            fa = group_fairness_audit(results[name]["model"], split["X_test"], split["y_test"], df[group_col])
            if fa.empty:
                st.info("Not enough test-set observations per group to compute reliable rates.")
                continue
            colA, colB = st.columns(2)
            with colA:
                fig_fpr = px.bar(fa, x="group", y=["fpr_%", "fnr_%"], barmode="group",
                                  title=f"{name}: FPR / FNR by {group_options[group_col]}",
                                  labels={"value": "%", "group": group_options[group_col]})
                st.plotly_chart(fig_fpr, width='stretch')
            with colB:
                fig_rate = px.bar(fa, x="group", y=["predicted_repudiation_rate_%", "actual_repudiation_rate_%"],
                                   barmode="group", title=f"{name}: predicted vs actual repudiation rate",
                                   labels={"value": "%", "group": group_options[group_col]})
                st.plotly_chart(fig_rate, width='stretch')
            st.dataframe(fa, width='stretch')

    st.markdown("---")
    st.subheader("Feature importance (tree-based models)")
    st.caption(
        "Which features drive each model's predictions most? If a protected "
        "attribute (gender, age, state, zone) ranks highly, that model is "
        "leaning on it directly — worth scrutiny even if the historical "
        "settlement data itself didn't show a significant gap on that "
        "attribute."
    )
    imp_cols = st.columns(2)
    for col, name in zip(imp_cols, ["Random Forest", "Gradient Boosting"]):
        model = results[name]["model"]
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
            fig_imp = px.bar(imp.sort_values(), orientation="h", title=f"{name} — top 15 feature importances")
            col.plotly_chart(fig_imp, width='stretch')


# ============================================================================
# PAGE 7 — FINDINGS & RECOMMENDATIONS
# ============================================================================
elif page.startswith("7"):
    st.title("Findings & Recommendations")

    st.subheader("Descriptive findings")
    st.markdown(
        "- Of 1,790 death claims, **68.0% were approved and 32.0% were "
        "repudiated**.\n"
        "- Repudiation rate varies sharply by **premium payment mode**: "
        "single-premium 10.1%, monthly 32.1%, annual 30.4%, half-yearly "
        "48.0%, quarterly 55.0%.\n"
        "- **Non-medically-underwritten** policies are repudiated nearly twice "
        "as often as medically-underwritten ones (33.6% vs 18.9%).\n"
        "- **'Non-early' claims** (outside the early-policy window) are "
        "repudiated more than 'early' claims (37.2% vs 23.0%) — counter to the "
        "usual fraud-screening expectation that early claims draw more scrutiny.\n"
        "- Claims with a **missing occupation field** are approved 93.8% of "
        "the time, versus 66.8% when occupation is recorded."
    )

    st.subheader("Diagnostic findings (statistically tested)")
    st.markdown(
        "- **Gender is NOT a statistically significant predictor** of "
        "repudiation, univariately (chi-square p ≈ 0.16) or in the "
        "multivariate audit controlling for other factors. The disparate-"
        "impact ratio for males vs females is 0.94 — above the 0.8 screening "
        "threshold. The data does not support a gender-bias hypothesis.\n"
        "- **Payment mode, underwriting type (medical/non-medical), and "
        "occupation/zone/state are all statistically significant** "
        "(p < 0.001) and remain associated with repudiation after controlling "
        "for income, sum assured, age and over-insurance ratio.\n"
        "- Quarterly and half-yearly payers show disparate-impact ratios of "
        "**0.50 and 0.58** respectively against single-premium payers — well "
        "below the 0.8 screening threshold and the largest gaps found in the "
        "dataset.\n"
        "- The **over-insurance ratio (sum assured ÷ income) is a genuine, "
        "statistically significant risk driver** of repudiation — a sign the "
        "models and tests are also picking up legitimate underwriting signal, "
        "not only process artefacts.\n"
        "- The **occupation-missing and income-zero patterns both predict "
        "lower repudiation**, even controlling for other factors — i.e. "
        "thinner case files are, if anything, settled *more* favourably, "
        "which is the opposite of what risk-based scrutiny would imply."
    )

    st.subheader("Model fairness findings")
    st.markdown(
        "- Random Forest and Gradient Boosting achieve the best test-set F1 "
        "scores; KNN's apparent near-perfect training accuracy is an artefact "
        "of distance-weighted voting and should be ignored when judging fit.\n"
        "- Across all four models, the **predicted repudiation rate for male "
        "claimants is higher relative to female claimants than the actual "
        "historical gap** — e.g. Random Forest predicts repudiation for 42.1% "
        "of male test claims vs 27.1% of female, while the *actual* rates are "
        "32.2% vs 30.6%. The model's **False Positive Rate is also higher for "
        "males** in every model (e.g. Random Forest: 28.5% male vs 8.5% "
        "female).\n"
        "- This means a model trained on this data, if used operationally, "
        "would flag male claims as repudiation risks more often than the "
        "underlying outcome gap justifies — a model-amplification effect "
        "worth correcting (e.g. via threshold recalibration per group, or "
        "removing/regularising features that proxy for gender) before any "
        "production use."
    )

    st.subheader("Recommendations")
    st.markdown(
        "1. **Audit the payment-mode and underwriting-type disparities "
        "operationally** — pull a sample of quarterly/half-yearly-mode and "
        "non-medical repudiations for case-file review to determine whether "
        "the gap reflects genuine risk differences (e.g. lower-value policies "
        "skipping medical underwriting) or inconsistent claims-team practice.\n"
        "2. **Investigate the 'non-early claims repudiated more' pattern** — "
        "this contradicts standard fraud-screening logic and may indicate a "
        "data-labelling issue, a process change over time, or a genuine "
        "finding worth understanding before relying on `EARLY_NON` in any "
        "future scoring.\n"
        "3. **Tighten data-capture practice for `PI_OCCUPATION` and "
        "`PI_ANNUAL_INCOME`** — their missingness is itself predictive of "
        "outcome, suggesting case files are not uniformly completed before a "
        "decision is made.\n"
        "4. **Do not deploy any of these models as-is for automated/assisted "
        "decisions** without group-wise threshold calibration — the fairness "
        "audit shows male claimants would be over-flagged relative to their "
        "actual risk.\n"
        "5. **Re-run this audit periodically** (e.g. quarterly) as new claims "
        "settle, to confirm whether identified disparities are narrowing, "
        "widening, or stable."
    )

    st.warning(
        "**Scope note:** every test above is correlational and based on a "
        "single ~1,800-row historical extract. None of it establishes "
        "intentional discrimination, and several flagged disparities (e.g. "
        "the over-insurance ratio) reflect legitimate underwriting risk "
        "rather than bias. Treat this dashboard as a triage tool that "
        "narrows down where a human investigation should focus — not as a "
        "final verdict."
    )
