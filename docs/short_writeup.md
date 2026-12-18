# Project 2 Short Write-Up: "Who is most likely to join?"

## 1. Problem
Admissions counselors at a training institute receive hundreds of course inquiries but have limited calling capacity each day. Calling leads in raw arrival order wastes counselor time on low-intent or fake inquiries while high-intent applicants wait too long and lose momentum.

**Goal:** Rank incoming leads immediately after inquiry submission (**T0, pre-first-call**) by their probability of joining (`joined = 1`: enrolled and paid admission within **14 days** of inquiry), surface the **top 3 understandable reasons** behind each lead's rank, flag dirty/suspicious records, and close the loop with counselor outcome feedback.

## 2. Solution Architecture
The application is built with Python, Streamlit, `scikit-learn`, and SQLite:
- **Pre-Call Leakage Guard (`src/cleaning.py`):** Automatically detects and drops post-call columns (e.g., `call_duration_sec`, `counselor_notes`, `follow_up_count`, `demo_attended`, `discount_offered`, or any `joined` target column on inference CSVs) before scoring.
- **Data Cleaning & Flagging (`src/cleaning.py`):** Normalizes contact and numeric/categorical fields and classifies every row as `Clean`, `Warning`, or `Suspicious` (duplicate `lead_id`/email/phone, out-of-range age `<15` or `>70`, disposable email domain, placeholder/test names, malformed email/phone, or future `inquiry_date`).
- **Modeling & Explanations (`src/modeling.py`):** Trains a baseline `LogisticRegression` pipeline and a `HistGradientBoostingClassifier` pipeline on a chronological 75/25 split by `inquiry_date`. Ranks scored leads descending with `High` ($\ge 0.60$), `Medium` ($0.35\text{–}0.60$), and `Low` ($<0.35$) tiers, and generates **Top 3 plain-English reasons** per lead via grouped feature perturbation against the training median/mode reference.
- **Workflow & Governance (`app.py`, `src/storage.py`, `src/governance.py`):** Provides PBKDF2-hashed sign-in/registration, CSV upload + built-in sample loaders, ranked CSV export, counselor feedback logging (`Joined` / `Not joined`), upload history, a model card, subgroup fairness checks, and Population Stability Index (PSI) data-drift alerts.

## 3. Dataset
Because public education lead datasets typically mix post-call counselor interactions without strict pre-call timestamps, this project uses an **honestly labelled synthetic dataset** generated deterministically by `src/data_generator.py`:
- **`data/training_leads.csv` (1,800 rows):** Historical inquiries (`2026-04-01` to `2026-11-06`) with the 14-day `joined` label (`9` injected suspicious rows excluded from training; `1,791` clean/warning rows split chronologically into `1,343` train and `448` validation rows, ~`57.7%` join rate).
- **`data/sample_new_leads.csv` (120 rows):** Unlabelled test upload batch (`111` clean, `2` warning, `7` suspicious rows) including an accidental post-call `call_duration_sec` column to demonstrate the leakage guard.
- **`data/sample_drifted_leads.csv` (120 rows):** Unlabelled batch with intentional covariate shift (later `days_to_next_batch`, higher `Paid Social` & `Tier 3` share) to demonstrate PSI drift alerts.

## 4. Findings & Model Comparison
Evaluated on the chronological validation split (`448` rows, `2026-09-12` to `2026-11-06`):

| Metric | Baseline (`LogisticRegression`) | Active (`HistGradientBoostingClassifier`) |
| --- | ---: | ---: |
| **ROC-AUC** | 0.6850 | **0.6938** |
| **PR-AUC** | **0.7377** | 0.7287 |
| **F1 (@ 0.50)** | 0.7000 | **0.7124** |
| **Accuracy (@ 0.50)** | 0.6384 | **0.6629** |
| **Brier Score** *(lower is better)* | **0.2229** | 0.2243 |
| **Top-30% Capture** | **0.4147** | 0.4031 |

**Key Takeaways:**
1. **Split victory across metrics:** `HistGradientBoostingClassifier` was promoted as the active model because `src/modeling.py` selects the model with higher validation **ROC-AUC** (`0.6938` vs. `0.6850`), and it also led on F1 and Accuracy. However, the **Baseline `LogisticRegression` outperformed the active model on PR-AUC (`0.7377` vs. `0.7287`), Top-30% Capture (`0.4147` vs. `0.4031`), and Brier calibration (`0.2229` vs. `0.2243`)**. Because the synthetic propensity signal is largely additive with only a few interaction terms, a regularized linear model ranks the very top 30% of leads slightly better on 1,343 training rows.
2. **Quality & Drift Verification:** On `sample_new_leads.csv`, the pipeline stripped `call_duration_sec`, flagged `7` suspicious and `2` warning rows, and reported `Stable` drift (`max_psi = 0.0764`). On `sample_drifted_leads.csv`, it raised `High Drift Alert` (`max_psi = 1.6837`, severe drift in `days_to_next_batch`, `inquiry_channel`, and `city_tier`).

## 5. Next Steps
1. **Replace synthetic data with real pre-call CRM history** (minimum 3–6 months of timestamped inquiries and verified 14-day enrollment outcomes) and re-tune thresholds.
2. **Align model selection metric with business goal:** Update model selection to weigh **Top-K Capture** and **PR-AUC** alongside ROC-AUC (or test a regularized calibrated ensemble) before preferring tree boosting over logistic regression.
3. **Productionize persistence & fairness monitoring:** Move from local SQLite (`app_data.db`) to managed Postgres for multi-counselor cloud deployments, and review TPR disparities across `work_status` and `inquiry_channel` before using tiers for automated routing.
