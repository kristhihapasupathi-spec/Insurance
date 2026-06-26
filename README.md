# Claim Settlement Bias Audit

A Streamlit dashboard that investigates whether life-insurance death-claim
settlement decisions are applied inconsistently across policyholder
segments — and, separately, whether machine-learning models trained on the
historical decisions would replicate or amplify any disparity found.

The dashboard covers, end to end:

1. **Descriptive analysis** — cross-tabulation of settlement outcome
   (Approved vs. Repudiated) against every categorical and binned variable
   in the dataset.
2. **Diagnostic bias analysis** — chi-square tests of independence,
   four-fifths-rule disparate-impact ratios, and a multivariate logistic
   regression audit that checks whether each factor's association with
   repudiation survives controlling for the others.
3. **Feature engineering** — missingness flags, log transforms, an
   over-insurance ratio, and grouping of high-cardinality categoricals,
   all inspectable on their own dashboard page.
4. **Predictive modeling** — KNN, Decision Tree, Random Forest, and
   Gradient Boosting classifiers, each tuned with grid search, with
   train/test accuracy, precision, recall, F1, ROC AUC, confusion
   matrices, and FP/FN percentage-of-error breakdowns.
5. **Model fairness audit** — per-group false-positive/false-negative
   rates for the trained models, to separate "the historical data shows a
   gap" from "the model makes the gap worse."
6. **Findings & recommendations** — a written synthesis of everything
   above (also provided as a standalone document, see `FINDINGS.md`).

The dataset is not assumed to be biased going in, and the dashboard does
not assert intent anywhere — it quantifies disparities so a human
investigator (e.g. a claims officer or compliance reviewer) can decide
what, if anything, warrants follow-up.

## Project structure

```
claim_bias_audit/
├── app.py                  # Streamlit dashboard (7 pages)
├── requirements.txt
├── README.md
├── FINDINGS.md             # Written summary of results, readable without running the app
├── .gitignore
├── .streamlit/
│   └── config.toml         # Theme + server settings
├── data/
│   └── Insurance.csv       # Bundled sample dataset (1,790 claims)
└── src/
    ├── __init__.py
    ├── data_processing.py  # Cleaning + feature engineering
    ├── bias_analysis.py    # Crosstab, chi-square, disparate impact, logistic audit
    └── modeling.py         # Train/evaluate KNN, Decision Tree, RF, GB; fairness audit
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Use the sidebar to navigate
between the seven pages. An optional file-uploader lets you swap in a
different CSV with the same column schema — if nothing is uploaded, the
bundled `data/Insurance.csv` is used.

## Deploy to Streamlit Community Cloud (via GitHub)

1. **Create a new GitHub repository** and push this folder's contents to it:

   ```bash
   cd claim_bias_audit
   git init
   git add .
   git commit -m "Claim settlement bias audit dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```

2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in
   with your GitHub account.
3. Click **"New app"**, select the repository, branch (`main`), and set
   the main file path to **`app.py`**.
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt`
   automatically and launch the app — no server configuration needed.
5. Any time you `git push` a change to the repo, the deployed app
   redeploys automatically.

No secrets or API keys are required — the app only reads the bundled CSV
or a CSV you upload through the browser.

## Notes on the analysis

- The target variable is `POLICY_STATUS`, collapsed to a binary outcome:
  `Repudiated` (1) vs. `Approved` (0). Repudiation is the minority class
  at roughly 32% of claims.
- Models are deliberately trained **with** sensitive attributes (gender,
  age, state, zone) included as features. The point of the audit is to
  measure how much those attributes drive the decision/predictions, not
  to hide that signal from the model — removing them would not remove
  bias that is encoded indirectly through correlated features, and would
  make it impossible to run the fairness audit in Page 6.
- All statistics, model metrics, and tables in the dashboard and in
  `FINDINGS.md` are computed live from `data/Insurance.csv` using the
  code in `src/` — nothing is hard-coded.
