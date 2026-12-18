# Rebuild Guide (From Scratch)

Exact steps to recreate the environment, regenerate the synthetic datasets and model bundle, run the test suite, and launch the Streamlit app.

## 1. Prerequisites
- Python **3.11+** (verified on **Python 3.13.7** on Windows).
- Terminal opened in the project root:
  ```powershell
  cd c:\Users\EASYSKILL\Documents\Neel\Project_2_Lead_Ranking
  ```

## 2. Create a Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Installed packages defined in `requirements.txt`:
- `streamlit>=1.35.0`
- `pandas>=2.2.0`
- `numpy>=1.26.0`
- `scikit-learn>=1.4.0`
- `joblib>=1.3.0`
- `plotly>=5.20.0`
- `pytest>=8.0.0`

## 3. Regenerate Synthetic Datasets
Run the deterministic data generator to (re)create `data/training_leads.csv`, `data/sample_new_leads.csv`, and `data/sample_drifted_leads.csv`:
```powershell
python -m src.data_generator
```
Expected output:
```text
Generated train=1800, sample_new=120, drifted=120
```

## 4. (Optional) Train & Save the Model Bundle Explicitly
`app.py` trains and saves `artifacts/lead_ranking_bundle.joblib` automatically on first run if it does not exist. To rebuild the model bundle manually beforehand:
```powershell
python -c "from src.data_generator import generate_all_datasets; from src.modeling import train_and_save_models; tr, _, _ = generate_all_datasets(); b = train_and_save_models(tr, save=True); print('Active:', b.active_model_name)"
```

## 5. Run Automated Tests
`pytest.ini` configures `pythonpath = .` and `testpaths = tests`. Run:
```powershell
pytest -v
```
All **6** tests in `tests/test_lead_ranking.py` should pass:
- `test_datasets_generated_and_valid`
- `test_leakage_guard_and_suspicious_flagging`
- `test_model_comparison_ranking_and_top3_reasons`
- `test_governance_fairness_card_and_drift`
- `test_storage_auth_history_and_feedback`
- `test_streamlit_app_smoke`

*(Note: `test_streamlit_app_smoke` runs `app.py` via `AppTest`, which initializes `app_data.db` and logs one sample upload batch. To start with an empty history/database afterward, delete `app_data.db` before launching the app.)*

## 6. Launch the Streamlit Web App
```powershell
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Demo Sign-In Accounts
- **Counselor:** `counselor` / `counselor123`
- **Admin:** `admin` / `admin123`

### Quick Walkthrough After Launch
1. Sign in with a demo account (or create a new account on the right panel).
2. In **Upload & Rank Leads**, click **Load Sample Leads** to test leakage blocking (`call_duration_sec`), suspicious row flagging, Top-3 reasons, and CSV download, or click **Load Drifted Sample Leads** to trigger the PSI High Drift Alert.
3. In **Counselor Feedback**, change lead outcomes to `Joined` / `Not joined` and click **Save Feedback Changes**.
4. Inspect past batches in **Upload History** and review metrics, the Model Card, subgroup fairness, and PSI drift details in **Model Card, Fairness & Drift**.
