"""Automated tests for data generation, leakage guard, modeling, governance, storage, and UI."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.cleaning import inspect_and_clean_leads
from src.config import PRECALL_FEATURES, TARGET_COL
from src.data_generator import generate_all_datasets
from src.governance import compute_data_drift, compute_fairness_checks, get_model_card
from src.modeling import score_and_rank_leads, train_and_save_models
from src.storage import (
    authenticate_user,
    create_user,
    get_batch_leads,
    get_feedback_summary,
    init_db,
    list_batches,
    save_batch_predictions,
    update_lead_feedback,
)


@pytest.fixture(scope="module")
def datasets():
    return generate_all_datasets(force=True)


@pytest.fixture(scope="module")
def trained_bundle(datasets):
    train_df, _, _ = datasets
    return train_and_save_models(train_df, save=False)


def test_datasets_generated_and_valid(datasets):
    train_df, sample_df, drifted_df = datasets
    assert len(train_df) == 1800
    assert TARGET_COL in train_df.columns
    assert TARGET_COL not in sample_df.columns
    assert len(sample_df) == 120
    assert len(drifted_df) == 120
    for feat in PRECALL_FEATURES:
        assert feat in train_df.columns
        assert feat in sample_df.columns


def test_leakage_guard_and_suspicious_flagging(datasets):
    _, sample_df, _ = datasets
    df_with_leak = sample_df.copy()
    df_with_leak["counselor_notes"] = "Very interested"
    df_with_leak["joined"] = 1  # Should be dropped during inference

    cleaned_df, report = inspect_and_clean_leads(df_with_leak, is_training=False)
    assert "call_duration_sec" in report.dropped_leakage_cols
    assert "counselor_notes" in report.dropped_leakage_cols
    assert report.dropped_target_col is True
    assert "call_duration_sec" not in cleaned_df.columns
    assert "counselor_notes" not in cleaned_df.columns
    assert "joined" not in cleaned_df.columns
    assert report.suspicious_rows >= 4

    # Verify future date is flagged
    future_row = sample_df.iloc[[0]].copy()
    future_row.loc[future_row.index[0], "inquiry_date"] = (date.today() + timedelta(days=10)).isoformat()
    cleaned_future, _ = inspect_and_clean_leads(future_row, is_training=False)
    assert cleaned_future.iloc[0]["quality_status"] == "Suspicious"


def test_model_comparison_ranking_and_top3_reasons(datasets, trained_bundle):
    _, sample_df, _ = datasets
    base_metrics = trained_bundle.metrics["Baseline (Logistic Regression)"]
    better_metrics = trained_bundle.metrics["Better Model (HistGradientBoosting)"]

    assert 0.65 <= base_metrics["roc_auc"] <= 1.0
    assert 0.65 <= better_metrics["roc_auc"] <= 1.0
    assert better_metrics["roc_auc"] >= base_metrics["roc_auc"] - 0.02

    cleaned_df, _ = inspect_and_clean_leads(sample_df, is_training=False)
    ranked_df = score_and_rank_leads(trained_bundle, cleaned_df)

    assert len(ranked_df) == len(sample_df)
    assert ranked_df["join_probability"].is_monotonic_decreasing
    assert set(ranked_df["priority_tier"]).issubset({"High", "Medium", "Low"})
    for col in ("reason_1", "reason_2", "reason_3"):
        assert ranked_df[col].notna().all()
        assert (ranked_df[col].str.len() > 10).all()


def test_governance_fairness_card_and_drift(datasets, trained_bundle):
    _, sample_df, drifted_df = datasets

    card = get_model_card(trained_bundle)
    assert "14 days" in card["target_definition"]
    assert len(card["limitations"]) >= 3

    fairness_df, fairness_summary = compute_fairness_checks(trained_bundle.validation_eval_df)
    assert not fairness_df.empty
    assert not fairness_summary.empty
    assert "TPR Spread" in fairness_summary.columns

    clean_sample, _ = inspect_and_clean_leads(sample_df, is_training=False)
    clean_drifted, _ = inspect_and_clean_leads(drifted_df, is_training=False)

    _, stable_summary = compute_data_drift(trained_bundle.training_reference_df, clean_sample)
    drift_df, drift_summary = compute_data_drift(trained_bundle.training_reference_df, clean_drifted)

    assert stable_summary["overall_status"] == "Stable"
    assert drift_summary["overall_status"] in {"Moderate Drift Warning", "High Drift Alert"}
    assert drift_summary["max_psi"] > stable_summary["max_psi"]
    assert not drift_df.empty


def test_storage_auth_history_and_feedback(tmp_path, datasets, trained_bundle):
    db_file = tmp_path / "test_app.db"
    init_db(db_path=db_file)

    assert authenticate_user("counselor", "counselor123", db_path=db_file) is not None
    assert authenticate_user("counselor", "wrongpw", db_path=db_file) is None

    ok, _ = create_user("neel", "Neel Counselor", "secret123", db_path=db_file)
    assert ok is True
    assert authenticate_user("neel", "secret123", db_path=db_file) is not None

    _, sample_df, _ = datasets
    cleaned_df, clean_report = inspect_and_clean_leads(sample_df, is_training=False)
    ranked_df = score_and_rank_leads(trained_bundle, cleaned_df)

    batch_id = save_batch_predictions(
        uploaded_by="neel",
        filename="sample_new_leads.csv",
        ranked_df=ranked_df,
        clean_report=clean_report,
        model_used=trained_bundle.active_model_name,
        drift_status="Stable",
        db_path=db_file,
    )
    assert batch_id == 1

    batches = list_batches(db_path=db_file)
    assert len(batches) == 1
    assert int(batches.iloc[0]["total_rows"]) == len(sample_df)

    leads = get_batch_leads(batch_id, db_path=db_file)
    first_row_id = int(leads.iloc[0]["id"])
    update_lead_feedback(first_row_id, "Joined", "Paid admission fee", "neel", db_path=db_file)

    summary = get_feedback_summary(db_path=db_file)
    assert summary["reviewed"] == 1
    assert summary["joined"] == 1


def test_streamlit_app_smoke():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    # Sign-in screen renders first
    assert len(at.title) >= 1
    assert "Sign In" in [s.value for s in at.subheader]

    # Sign in using demo counselor credentials
    at.text_input[0].set_value("counselor")
    at.text_input[1].set_value("counselor123")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert "Who is Most Likely to Join?" in at.title[0].value

    # Click "Load Sample Leads" button to verify scoring, leakage guard, drift check, and ranking table
    sample_btns = [b for b in at.button if "Load Sample Leads" in b.label]
    assert len(sample_btns) == 1
    sample_btns[0].click()
    at.run()
    assert not at.exception
    assert any("Ranked Leads" in s.value for s in at.subheader)
