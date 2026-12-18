"""Model training, baseline comparison, lead ranking, and Top-3 local reasons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import inspect_and_clean_leads
from src.config import (
    ARTIFACTS_DIR,
    DATE_COL,
    FEATURE_DISPLAY_NAMES,
    MODEL_BUNDLE_PATH,
    PRECALL_CATEGORICAL_COLS,
    PRECALL_FEATURES,
    PRECALL_NUMERIC_COLS,
    PRIORITY_HIGH_THRESHOLD,
    PRIORITY_MEDIUM_THRESHOLD,
    TARGET_COL,
)


@dataclass
class ModelBundle:
    baseline_model: Pipeline
    better_model: Pipeline
    active_model_name: str
    metrics: Dict[str, Dict[str, float]]
    reference_row: Dict[str, Any]
    training_summary: Dict[str, Any]
    validation_eval_df: pd.DataFrame
    training_reference_df: pd.DataFrame


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, PRECALL_NUMERIC_COLS),
            ("cat", categorical_pipe, PRECALL_CATEGORICAL_COLS),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    top_k = max(1, int(np.ceil(0.30 * len(y_true))))
    top_indices = np.argsort(-y_prob)[:top_k]
    total_positives = max(1, int(y_true.sum()))
    top_30_capture = float(y_true[top_indices].sum() / total_positives)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "top_30_capture": round(top_30_capture, 4),
    }


def train_and_save_models(train_raw_df: pd.DataFrame, save: bool = True) -> ModelBundle:
    """Train Baseline (LogisticRegression) and Better (HistGradientBoosting) on chronological split."""
    cleaned_df, clean_report = inspect_and_clean_leads(train_raw_df, is_training=True)

    # Exclude rows missing target or flagged as blatantly corrupt/suspicious during training
    valid_df = cleaned_df[
        cleaned_df[TARGET_COL].isin([0, 1]) & (cleaned_df["quality_status"] != "Suspicious")
    ].copy()
    valid_df[TARGET_COL] = valid_df[TARGET_COL].astype(int)

    # Chronological split by inquiry_date to prevent temporal leakage
    valid_df = valid_df.sort_values(DATE_COL).reset_index(drop=True)
    split_idx = int(len(valid_df) * 0.75)
    train_split = valid_df.iloc[:split_idx].copy()
    val_split = valid_df.iloc[split_idx:].copy()

    X_train = train_split[PRECALL_FEATURES]
    y_train = train_split[TARGET_COL].to_numpy()
    X_val = val_split[PRECALL_FEATURES]
    y_val = val_split[TARGET_COL].to_numpy()

    baseline_pipe = Pipeline(
        steps=[
            ("prep", _build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    better_pipe = Pipeline(
        steps=[
            ("prep", _build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.06,
                    max_depth=5,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )

    baseline_pipe.fit(X_train, y_train)
    better_pipe.fit(X_train, y_train)

    base_val_probs = baseline_pipe.predict_proba(X_val)[:, 1]
    better_val_probs = better_pipe.predict_proba(X_val)[:, 1]

    base_metrics = _compute_metrics(y_val, base_val_probs)
    better_metrics = _compute_metrics(y_val, better_val_probs)

    active_name = (
        "HistGradientBoostingClassifier"
        if better_metrics["roc_auc"] >= base_metrics["roc_auc"]
        else "LogisticRegression"
    )
    active_probs = better_val_probs if active_name == "HistGradientBoostingClassifier" else base_val_probs

    # Build reference baseline (median for numeric, mode for categorical) for Top-3 local reasons
    reference_row: Dict[str, Any] = {}
    for col in PRECALL_NUMERIC_COLS:
        reference_row[col] = float(X_train[col].median())
    for col in PRECALL_CATEGORICAL_COLS:
        mode_series = X_train[col].mode(dropna=True)
        reference_row[col] = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"

    val_eval = val_split.copy()
    val_eval["predicted_prob"] = active_probs
    val_eval["predicted_priority"] = assign_priority_tiers(active_probs)

    bundle = ModelBundle(
        baseline_model=baseline_pipe,
        better_model=better_pipe,
        active_model_name=active_name,
        metrics={
            "Baseline (Logistic Regression)": base_metrics,
            "Better Model (HistGradientBoosting)": better_metrics,
        },
        reference_row=reference_row,
        training_summary={
            "total_raw_rows": clean_report.total_rows,
            "used_clean_rows": len(valid_df),
            "excluded_suspicious_rows": clean_report.suspicious_rows,
            "train_rows": len(train_split),
            "val_rows": len(val_split),
            "train_join_rate": round(float(y_train.mean()), 4),
            "val_join_rate": round(float(y_val.mean()), 4),
            "train_date_min": str(train_split[DATE_COL].min()),
            "train_date_max": str(train_split[DATE_COL].max()),
            "val_date_min": str(val_split[DATE_COL].min()),
            "val_date_max": str(val_split[DATE_COL].max()),
        },
        validation_eval_df=val_eval,
        training_reference_df=X_train.copy(),
    )

    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_BUNDLE_PATH)

    return bundle


def load_or_train_bundle(train_csv_df: pd.DataFrame | None = None) -> ModelBundle:
    """Load persisted model bundle or train from training CSV."""
    if MODEL_BUNDLE_PATH.exists():
        return joblib.load(MODEL_BUNDLE_PATH)
    if train_csv_df is None:
        raise FileNotFoundError("Model bundle missing and no training data provided.")
    return train_and_save_models(train_csv_df, save=True)


def assign_priority_tiers(probs: np.ndarray) -> List[str]:
    tiers: List[str] = []
    for p in probs:
        if p >= PRIORITY_HIGH_THRESHOLD:
            tiers.append("High")
        elif p >= PRIORITY_MEDIUM_THRESHOLD:
            tiers.append("Medium")
        else:
            tiers.append("Low")
    return tiers


def _format_feature_reason(feature: str, raw_value: Any, delta_prob: float) -> str:
    label = FEATURE_DISPLAY_NAMES.get(feature, feature)
    if pd.isna(raw_value):
        val_str = "missing"
    elif isinstance(raw_value, float) and raw_value.is_integer():
        val_str = str(int(raw_value))
    else:
        val_str = str(raw_value)

    pp = round(delta_prob * 100, 1)
    sign = "+" if pp >= 0 else ""
    direction = "increases likelihood" if pp >= 0 else "lowers likelihood"
    return f"{label} = {val_str} ({sign}{pp} pp, {direction})"


def explain_top3_reasons(
    model: Pipeline,
    X: pd.DataFrame,
    reference_row: Dict[str, Any],
) -> List[Tuple[str, str, str]]:
    """Compute top 3 plain-English probability drivers per lead via grouped reference perturbation."""
    n_rows = len(X)
    if n_rows == 0:
        return []

    X_base = X[PRECALL_FEATURES].copy()
    base_probs = model.predict_proba(X_base)[:, 1]

    # Stack one perturbed block per feature so we run a single vectorized predict_proba call
    perturbed_blocks = []
    for feat in PRECALL_FEATURES:
        block = X_base.copy()
        block[feat] = reference_row[feat]
        perturbed_blocks.append(block)

    stacked = pd.concat(perturbed_blocks, ignore_index=True)
    perturbed_probs = model.predict_proba(stacked)[:, 1].reshape(len(PRECALL_FEATURES), n_rows)

    # delta[f_idx, row_idx] = base_prob - prob_without_feature_value
    deltas = base_probs[None, :] - perturbed_probs

    reasons_per_lead: List[Tuple[str, str, str]] = []
    for row_idx in range(n_rows):
        row_deltas = deltas[:, row_idx]
        top_feat_indices = np.argsort(-np.abs(row_deltas))[:3]
        formatted = [
            _format_feature_reason(
                PRECALL_FEATURES[f_idx],
                X_base.iloc[row_idx][PRECALL_FEATURES[f_idx]],
                float(row_deltas[f_idx]),
            )
            for f_idx in top_feat_indices
        ]
        reasons_per_lead.append((formatted[0], formatted[1], formatted[2]))

    return reasons_per_lead


def score_and_rank_leads(
    bundle: ModelBundle,
    cleaned_df: pd.DataFrame,
) -> pd.DataFrame:
    """Predict joining probabilities, assign priority tiers, attach Top-3 reasons, and sort descending."""
    active_model = (
        bundle.better_model
        if bundle.active_model_name == "HistGradientBoostingClassifier"
        else bundle.baseline_model
    )

    X = cleaned_df[PRECALL_FEATURES]
    probs = active_model.predict_proba(X)[:, 1]
    reasons = explain_top3_reasons(active_model, X, bundle.reference_row)

    result = cleaned_df.copy()
    result["join_probability"] = np.round(probs, 4)
    result["join_probability_pct"] = np.round(probs * 100.0, 1)
    result["priority_tier"] = assign_priority_tiers(probs)
    result["reason_1"] = [r[0] for r in reasons]
    result["reason_2"] = [r[1] for r in reasons]
    result["reason_3"] = [r[2] for r in reasons]

    # Sort highest probability first, placing Clean/Warning ahead of Suspicious on exact ties
    quality_rank = result["quality_status"].map({"Clean": 0, "Warning": 1, "Suspicious": 2}).fillna(2)
    result["_q_rank"] = quality_rank
    result = (
        result.sort_values(by=["join_probability", "_q_rank"], ascending=[False, True])
        .drop(columns=["_q_rank"])
        .reset_index(drop=True)
    )
    result["rank"] = np.arange(1, len(result) + 1)
    return result
