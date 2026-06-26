# Claim Settlement Bias Audit — Findings

Dataset: 1,790 life-insurance death claims, 14 raw columns (27 after feature
engineering). Outcome variable: `POLICY_STATUS`, collapsed to `Repudiated`
(31.96% of claims) vs. `Approved` (68.04%). All figures below were computed
directly from `data/Insurance.csv` using the code in `src/`; none are
estimated or assumed.

## 1. Descriptive analysis

Cross-tabulating settlement outcome against every categorical and binned
variable (available in full on Dashboard Page 2) shows the approval rate
swings considerably by segment — from roughly 45% to 90% depending on
payment mode, and similarly wide ranges across occupation, zone, and state
groupings. Gender and age show comparatively narrow, unremarkable swings.
This descriptive pass only flags *where* gaps exist; Section 2 tests
whether each gap is statistically real or just sampling noise, and whether
it survives controlling for other factors.

## 2. Diagnostic bias analysis

### 2.1 Chi-square test of independence (outcome vs. each variable)

| Variable | χ² | p-value | Significant (α=0.05) |
|---|---|---|---|
| Occupation (grouped) | 229.13 | 2.4e-40 | **Yes** |
| Zone (grouped) | 169.27 | 1.2e-25 | **Yes** |
| State (grouped) | 112.54 | 5.2e-17 | **Yes** |
| Payment mode | 81.16 | 9.9e-17 | **Yes** |
| Early / non-early claim | 37.92 | 7.4e-10 | **Yes** |
| Occupation missing (flag) | 24.71 | 6.7e-07 | **Yes** |
| Medical / non-medical underwriting | 17.06 | 3.6e-05 | **Yes** |
| Gender | 1.99 | 0.158 | No |
| Reason for claim (grouped) | 14.19 | 0.288 | No |
| Age group | 6.11 | 0.295 | No |
| Reason missing (flag) | 0.70 | 0.403 | No |
| Income = 0 (flag) | 0.18 | 0.669 | No |

**Gender is not statistically associated with settlement outcome.** Seven
other variables are — most strongly occupation, geography (zone/state),
payment mode, claim timing (early/non-early), and underwriting type
(medical/non-medical).

### 2.2 Disparate impact (four-fifths rule, ratio < 0.8 flagged)

Ratio is each group's favorable (approved) rate divided by the
highest-rate group's rate.

| Variable | Groups (favorable rate, n) | Lowest ratio | Flagged? |
|---|---|---|---|
| Gender | M: 67.3% (n=1,454) vs F: 71.4% (n=336) | 0.942 | No |
| Payment mode | Single: 89.9% (n=148) → Quarterly: 45.0% (n=120) | 0.501 | **Yes** (4 of 5 modes) |
| Medical/non-medical | Medical: 81.1% (n=201) vs Non-medical: 66.4% (n=1,589) | 0.819 | No (borderline) |
| Early/non-early | Early: 77.0% (n=664) vs Non-early: 62.8% (n=1,126) | 0.816 | No (borderline) |
| Occupation missing | Missing: 93.8% (n=81) vs Captured: 66.8% (n=1,709) | 0.712 | **Yes** |
| Reason missing | Captured: 68.6% (n=1,409) vs Missing: 66.1% (n=381) | 0.965 | No |

Gender clears the four-fifths threshold comfortably. Payment mode fails it
outright — claimants paying quarterly or half-yearly are approved far less
often than those paying by single premium. Claims with a **missing**
occupation field are approved at a notably *higher* rate (93.8%) than
claims with occupation recorded (66.8%) — a pattern worth investigating
operationally (see Section 5).

### 2.3 Multivariate logistic regression audit

A logistic regression of repudiation on gender, claim timing, underwriting
type, payment mode, age, income, sum assured, over-insurance ratio, and
the two missingness flags simultaneously — to see which factors remain
associated with the outcome once the others are held constant. Model fit:
pseudo-R² = 0.083, likelihood-ratio p = 5.8e-32 (the model as a whole is
highly significant, even though it explains only a modest share of the
variation — most of what drives any individual claim's outcome isn't
captured by these factors alone).

| Factor | Odds ratio | p-value | Significant |
|---|---|---|---|
| Non-medical underwriting (vs. medical) | 3.04 | 1.0e-07 | **Yes** |
| Non-early claim (vs. early) | 1.88 | 9.0e-08 | **Yes** |
| Quarterly payment (vs. annual) | 2.50 | 4.4e-06 | **Yes** |
| Half-yearly payment (vs. annual) | 2.28 | 4.2e-06 | **Yes** |
| Over-insurance ratio (sum assured ÷ income) | ~1.000/unit | 7.0e-05 | **Yes** (small but real) |
| Single payment (vs. annual) | 0.41 | 4.1e-03 | **Yes** (lower odds) |
| Zero declared income (flag) | 0.13 | 6.7e-03 | **Yes** (lower odds; small group) |
| Log annual income | 0.86 | 0.011 | **Yes** (higher income → lower odds) |
| Occupation missing (flag) | 0.32 | 0.026 | **Yes** (lower odds) |
| Log sum assured | 1.12 | 0.068 | No (borderline) |
| Gender (Male vs. Female) | 1.16 | 0.286 | No |
| Reason missing (flag) | 1.12 | 0.474 | No |
| Age | 1.00 | 0.885 | No |
| Monthly payment (vs. annual) | 1.01 | 0.984 | No |

**This confirms the chi-square result and rules out confounding as the
explanation:** gender stays non-significant (p=0.29) even after
controlling for everything else. Underwriting type (non-medical claims
have ~3x the odds of repudiation), claim timing, and payment mode remain
the strongest, most significant drivers, and they are not explaining each
other away — each survives independently.

### Diagnostic conclusion

There is no statistical evidence that gender drives settlement decisions
in this dataset, by either test, before or after controlling for
confounders. The real, significant, and large disparities sit elsewhere:
how a claim was underwritten (medical vs. non-medical), how soon after
policy inception it was filed, how premiums were paid, and — most
strongly — occupation, zone, and state. Several of these (geography,
occupation) plausibly route through *operational* factors — e.g.
diff­erent branch offices, agents, or underwriting teams handling
different regions/occupations inconsistently — rather than a single root
cause, and would need claim-level case review to pin down further. The
"missing occupation/reason data approved more often" pattern in particular
suggests a process or data-capture inconsistency worth auditing
operationally, separate from any claimant characteristic.

## 3. Predictive modeling

Four classifiers were trained on a 90-feature one-hot-encoded table
(protected/sensitive attributes — gender, age, geography — were
deliberately **included**, since the goal is to measure how much they
drive predictions, not hide that signal). 75/25 stratified split (1,342
train / 448 test rows), `StandardScaler`-scaled, each tuned via 5-fold
`GridSearchCV` optimizing F1, with `class_weight="balanced"` where
supported (repudiation is the 32% minority class).

| Model | Train Acc | Test Acc | Precision | Recall | F1 | ROC AUC | FP % of errors | FN % of errors |
|---|---|---|---|---|---|---|---|---|
| KNN | 1.000 | 0.699 | 0.538 | 0.399 | 0.458 | 0.683 | 36.3% | 63.7% |
| Decision Tree | 0.766 | 0.638 | 0.453 | 0.636 | 0.529 | 0.727 | 67.9% | 32.1% |
| Random Forest | 0.836 | 0.739 | 0.574 | 0.706 | **0.633** | **0.805** | 64.1% | 35.9% |
| Gradient Boosting | 0.883 | 0.741 | **0.629** | 0.462 | 0.532 | 0.783 | 33.6% | 66.4% |

Best hyperparameters found: KNN (`n_neighbors=5, weights=distance`),
Decision Tree (`max_depth=None, min_samples_leaf=20`), Random Forest
(`max_depth=None, min_samples_leaf=5, n_estimators=250`), Gradient
Boosting (`learning_rate=0.1, max_depth=3, n_estimators=150`).

Confusion matrices (test set, n=448; positive class = Repudiated):

| Model | TN | FP | FN | TP | FP % of all predictions | FN % of all predictions |
|---|---|---|---|---|---|---|
| KNN | 256 | 49 | 86 | 57 | 10.9% | 19.2% |
| Decision Tree | 195 | 110 | 52 | 91 | 24.6% | 11.6% |
| Random Forest | 230 | 75 | 42 | 101 | 16.7% | 9.4% |
| Gradient Boosting | 266 | 39 | 77 | 66 | 8.7% | 17.2% |

**Random Forest is the best-rounded model** (highest F1 and ROC AUC,
strong recall) and is the most reliable choice if the goal is catching as
many true repudiation-worthy claims as possible. KNN's perfect training
accuracy (1.000) is a textbook overfitting signature — a distance-weighted
KNN can essentially memorize training points — and its test performance
(0.699 accuracy, 0.458 F1) confirms it generalizes worst of the four;
treat it as a baseline, not a deployment candidate.

**Why FP vs. FN matters here, specifically:** in this audit, a *False
Positive* means the model predicts "repudiate" on a claim that was
historically approved — the costly direction for the **claimant** if such
a model were used to flag claims. A *False Negative* means the model
predicts "approve" on a claim that was historically repudiated — the
costly direction for the **insurer**. Random Forest and Decision Tree
lean toward more FP-type errors (64–68% of their errors); KNN and
Gradient Boosting lean toward more FN-type errors (64–66%). Which error
profile is preferable depends entirely on whether this model would be
used as a denial-support tool (where FP risk to claimants should be
minimized) or a fraud/scrutiny-triage tool (where FN risk to the insurer
should be minimized) — that's a business decision, not a modeling one,
and should be made explicit before any such model is used outside this
audit.

## 4. Model fairness audit (gender)

The question here is different from Section 2: not "does the historical
data show a gender gap" (it doesn't, per Section 2), but "if these models
were used going forward, would *they* introduce or amplify one?" Each
trained model's test-set predictions were broken out by gender (female
n=85, male n=363 — the female subgroup is small, so treat its rates as
noisier estimates).

| Model | Group | n | FPR | FNR | Accuracy | Predicted repud. rate | Actual repud. rate |
|---|---|---|---|---|---|---|---|
| Random Forest | F | 85 | 8.5% | 30.8% | 84.7% | 27.1% | 30.6% |
| Random Forest | M | 363 | **28.5%** | 29.1% | 71.3% | **42.1%** | 32.2% |
| Gradient Boosting | F | 85 | 3.4% | 46.2% | 83.5% | 18.8% | 30.6% |
| Gradient Boosting | M | 363 | **15.0%** | 55.6% | 71.9% | 24.5% | 32.2% |
| Decision Tree | F | 85 | 33.9% | 53.8% | 60.0% | 37.6% | 30.6% |
| Decision Tree | M | 363 | 36.6% | 32.5% | 64.7% | 46.6% | 32.2% |
| KNN | F | 85 | 11.9% | 53.8% | 75.3% | 22.4% | 30.6% |
| KNN | M | 363 | 17.1% | 61.5% | 68.6% | 24.0% | 32.2% |

**Key finding: Random Forest and Gradient Boosting — the two
best-performing models — both give men a false-positive rate roughly
3–4x higher than women's (28.5% vs 8.5%, and 15.0% vs 3.4%, respectively),
even though actual historical repudiation rates are nearly identical
between genders (32.2% men vs. 30.6% women) and the raw four-fifths ratio
for gender was a healthy 0.94.** Random Forest's predicted repudiation
rate for men (42.1%) overshoots their actual historical rate (32.2%) by
about 10 points, while for women the predicted rate (27.1%) sits close to
actual (30.6%). In other words, these two models would create a sharper
gender disparity in practice than ever existed in the underlying
settlement history. Decision Tree is the outlier — its FPR gap is small
and its FNR gap runs the *other* direction — making it the least
gender-consistent model by a different measure, but not in the same
amplifying pattern as RF/GB.

**This is the audit's central, somewhat counter-intuitive finding: the
bias risk here is concentrated in the predictive models, not in the
historical settlement process they were trained on.** If any of these
models were deployed to support or automate claim decisions, the
fairness audit (Dashboard Page 6) should be re-run on live outcomes
before and after deployment, and the female subgroup's small sample size
should be grown before drawing firm conclusions.

## 5. Recommendations

Three threads, in priority order:

1. **Investigate underwriting type, claim timing, and payment mode as
   process variables**, not just statistical correlates — pull a sample of
   non-medical / non-early / quarterly-payment repudiated claims for case
   review to determine whether the elevated repudiation rate reflects
   genuine risk difference (e.g. non-medical policies carry less
   pre-verified information) or inconsistent handling.
2. **Audit why occupation/reason fields go unrecorded, and what happens to
   those claims** — they are approved at a meaningfully higher rate, which
   could reflect lighter scrutiny on incomplete files rather than any
   underlying risk factor. This is a data-capture/process question, easily
   actionable.
3. **Do not deploy Random Forest or Gradient Boosting as-is for any
   claim-triage use case without first mitigating the gender FPR gap** —
   either via fairness-constrained training, a gender-blinded feature set
   tested against the same audit, or post-hoc threshold adjustment by
   group — and re-validate with a larger female sample before relying on
   the corrected rates.

All numbers in this document are reproducible by running the dashboard
(`streamlit run app.py`) against `data/Insurance.csv`, or by re-running
`src/bias_analysis.py` and `src/modeling.py` directly.
