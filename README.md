# EasySkillOS — Project 2: "Who is most likely to join?"

A beginner-friendly **lead-ranking web app** for a training institute, built with Python, Streamlit, scikit-learn, and SQLite.

## Problem Definition & Pre-Call Boundary
- **Target (`joined`):** `1` if the lead enrolled and paid admission within **14 days** of inquiry; `0` otherwise.
- **Prediction Moment:** **T0 (Pre-first-call)** — immediately after inquiry intake, before any counselor outreach.
- **Data Origin:** Honestly labelled synthetic data generated deterministically by `src/data_generator.py` (`data/training_leads.csv`, `data/sample_new_leads.csv`, `data/sample_drifted_leads.csv`).
- **Leakage Guard:** Post-call columns (e.g., `call_duration_sec`, `counselor_notes`, `follow_up_count`, `demo_attended`, `discount_offered`) and any `joined` column in inference uploads are automatically blocked before scoring.

## Project Structure
```text
Project_2_Lead_Ranking/
├── app.py                   # Streamlit web application
├── requirements.txt         # Lightweight Python dependencies
├── README.md                # Setup, run, and testing guide
├── docs/
│   ├── short_writeup.md     # Problem, solution, dataset, findings & model comparison
│   ├── honest_notes.md      # Synthetic disclosure, limitations, fairness & fixes
│   └── rebuild_guide.md     # Step-by-step setup, data generation, testing & launch
├── src/
│   ├── config.py            # Schema, pre-call features, leakage blocklist, thresholds
│   ├── data_generator.py    # Seeded synthetic training, sample, and drifted datasets
│   ├── cleaning.py          # Leakage guard, normalization, suspicious record flagging
│   ├── modeling.py          # Chronological split, Baseline vs HistGB, Top-3 local reasons
│   ├── governance.py        # Model card, subgroup fairness checks, PSI data-drift checks
│   └── storage.py           # SQLite auth, upload history, ranked predictions, counselor feedback
└── tests/
    └── test_lead_ranking.py # Automated test suite (pipeline, governance, storage, UI smoke)
```

## Setup Instructions

1. **Create & activate a virtual environment (recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **(Optional) Pre-generate synthetic CSVs and train the model bundle:**
   ```powershell
   python -m src.data_generator
   ```
   *(Note: `app.py` also generates the synthetic datasets and trains/caches the model automatically on first launch.)*

## Run the App
```powershell
streamlit run app.py
```

### Demo Sign-In Credentials
- **Counselor:** `counselor` / `counselor123`
- **Admin:** `admin` / `admin123`
- You can also create a new counselor account directly from the Sign-In screen.

## Features Included
1. **Sign-In & Account Creation** with salted PBKDF2 password hashing.
2. **CSV Upload & Sample Datasets:** Upload your own pre-call CSV or load built-in clean/noisy/drifted sample CSVs.
3. **Data Cleaning & Suspicious Flagging:** Flags duplicate IDs/contacts, invalid phones/emails, disposable email domains, placeholder names, out-of-range ages, and future dates.
4. **Baseline vs. Better Model Comparison:** Compares `LogisticRegression` vs. `HistGradientBoostingClassifier` on a chronological validation split.
5. **Ranked Results + Top 3 Understandable Reasons:** Ranks leads by probability (`High` / `Medium` / `Low`) with 3 plain-English probability drivers per lead and CSV download.
6. **Counselor Feedback & Upload History:** Mark leads as `Joined` / `Not joined` with notes, view observed conversion by priority tier, and revisit/download any historical batch.
7. **Model Card, Fairness Checks & Data-Drift Warning:** Includes intended use, limitations, subgroup parity metrics (`city_tier`, `work_status`, `inquiry_channel`), and PSI drift alerts.

## Run Tests
```powershell
pytest -v
```

## Documentation
- [Short Write-Up](docs/short_writeup.md) — Problem, solution architecture, synthetic dataset, model comparison, and next steps.
- [Honest Notes](docs/honest_notes.md) — Synthetic data disclosure, assumptions, limitations, fairness risks, free-tier constraints, and bug fixes.
- [Rebuild Guide](docs/rebuild_guide.md) — Exact commands to install dependencies, regenerate data, train/test, and launch the app.
