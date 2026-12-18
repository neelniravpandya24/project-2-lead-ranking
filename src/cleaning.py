"""Data cleaning, pre-call leakage guard, and suspicious record flagging."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    BANNED_POSTCALL_COLS,
    DATE_COL,
    DISPOSABLE_EMAIL_DOMAINS,
    ID_COL,
    PRECALL_CATEGORICAL_COLS,
    PRECALL_FEATURES,
    PRECALL_NUMERIC_COLS,
    SUSPICIOUS_NAME_TOKENS,
    TARGET_COL,
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
POSTCALL_PREFIXES = ("call_", "counselor_", "follow_up", "followup", "demo_", "discount_", "payment_", "admission_", "enrollment_")


@dataclass
class CleaningReport:
    total_rows: int
    clean_rows: int
    warning_rows: int
    suspicious_rows: int
    dropped_leakage_cols: List[str] = field(default_factory=list)
    dropped_target_col: bool = False
    auto_filled_metadata_cols: List[str] = field(default_factory=list)
    missing_value_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_lead_ids: int = 0
    duplicate_contacts: int = 0


def detect_leakage_columns(columns: List[str]) -> List[str]:
    """Identify columns that represent post-call or post-enrollment leakage."""
    flagged = []
    for col in columns:
        norm = col.strip().lower()
        if norm in BANNED_POSTCALL_COLS or norm.startswith(POSTCALL_PREFIXES):
            flagged.append(col)
    return flagged


def _clean_phone(val: object) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    digits = re.sub(r"\D", "", s)
    return digits


def _is_valid_phone(digits: str) -> bool:
    if len(digits) < 10 or len(digits) > 15:
        return False
    # Reject trivial repeated patterns like 9999999999 or 1234567890
    if len(set(digits[-10:])) <= 2 or digits[-10:] in {"1234567890", "0123456789"}:
        return False
    return True


def inspect_and_clean_leads(
    raw_df: pd.DataFrame,
    is_training: bool = False,
    reference_today: date | None = None,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Enforce pre-call boundary, normalize fields, and flag suspicious records."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded dataset is empty.")

    today = reference_today or date.today()
    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # 1. Leakage Guard: remove post-call columns immediately
    leakage_cols = detect_leakage_columns(list(df.columns))
    if leakage_cols:
        df = df.drop(columns=leakage_cols)

    dropped_target_col = False
    if not is_training and TARGET_COL in df.columns:
        df = df.drop(columns=[TARGET_COL])
        dropped_target_col = True

    # 2. Verify required pre-call features exist
    missing_features = [c for c in PRECALL_FEATURES if c not in df.columns]
    if missing_features:
        raise ValueError(
            "Missing required pre-call feature columns: " + ", ".join(missing_features)
        )

    if is_training and TARGET_COL not in df.columns:
        raise ValueError(f"Training data must include the target column '{TARGET_COL}'.")

    auto_filled: List[str] = []
    if ID_COL not in df.columns:
        df[ID_COL] = [f"LD-UP-{i + 1:04d}" for i in range(len(df))]
        auto_filled.append(ID_COL)
    if DATE_COL not in df.columns:
        df[DATE_COL] = today.isoformat()
        auto_filled.append(DATE_COL)
    for contact_col in ("full_name", "email", "phone"):
        if contact_col not in df.columns:
            df[contact_col] = ""
            auto_filled.append(contact_col)

    # 3. Type normalization and cleaning
    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    df["full_name"] = df["full_name"].fillna("").astype(str).str.strip()
    df["email"] = df["email"].fillna("").astype(str).str.strip().str.lower()
    df["phone_digits"] = df["phone"].apply(_clean_phone)
    df["phone"] = df["phone"].fillna("").astype(str).str.strip()

    for col in PRECALL_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in PRECALL_CATEGORICAL_COLS:
        df[col] = (
            df[col]
            .where(df[col].notna(), np.nan)
            .astype(object)
        )
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
        df.loc[df[col].isin(["", "nan", "None", "null", "N/A"]), col] = np.nan

    parsed_dates = pd.to_datetime(df[DATE_COL], errors="coerce").dt.date
    df[DATE_COL] = parsed_dates.astype(object)

    missing_value_counts = {
        col: int(df[col].isna().sum())
        for col in PRECALL_FEATURES
        if int(df[col].isna().sum()) > 0
    }

    # 4. Duplicate detection
    dup_id_mask = df[ID_COL].duplicated(keep=False) & (df[ID_COL] != "")
    dup_email_mask = df["email"].duplicated(keep=False) & (df["email"] != "")
    dup_phone_mask = df["phone_digits"].duplicated(keep=False) & (df["phone_digits"] != "")
    dup_contact_mask = dup_email_mask | dup_phone_mask

    # 5. Row-level suspicious & warning flags
    statuses: List[str] = []
    reasons_list: List[str] = []

    for idx, row in df.iterrows():
        suspicious_reasons: List[str] = []
        warning_reasons: List[str] = []

        if bool(dup_id_mask.loc[idx]):
            suspicious_reasons.append("Duplicate lead_id")
        if bool(dup_contact_mask.loc[idx]):
            suspicious_reasons.append("Duplicate email or phone")

        age_val = row["age"]
        if pd.notna(age_val) and (age_val < 15 or age_val > 70):
            suspicious_reasons.append(f"Out-of-range age ({int(age_val)})")

        days_val = row["days_to_next_batch"]
        if pd.notna(days_val) and (days_val < 0 or days_val > 180):
            warning_reasons.append(f"Unusual days_to_next_batch ({int(days_val)})")

        hour_val = row["inquiry_hour"]
        if pd.notna(hour_val) and (hour_val < 0 or hour_val > 23):
            warning_reasons.append(f"Invalid inquiry_hour ({int(hour_val)})")

        # Date checks
        inq_date = row[DATE_COL]
        if inq_date is None or pd.isna(inq_date):
            suspicious_reasons.append("Invalid inquiry_date")
        elif inq_date > today:
            suspicious_reasons.append(f"Future inquiry_date ({inq_date.isoformat()})")

        # Name & email & phone checks
        name_tokens = set(re.findall(r"[a-z]+", str(row["full_name"]).lower()))
        if name_tokens & SUSPICIOUS_NAME_TOKENS:
            suspicious_reasons.append("Placeholder/test name")

        email_val = str(row["email"])
        if email_val:
            if not EMAIL_REGEX.match(email_val):
                warning_reasons.append("Malformed email")
            else:
                local_part, domain = email_val.split("@", 1)
                if domain in DISPOSABLE_EMAIL_DOMAINS:
                    suspicious_reasons.append("Disposable email domain")
                if local_part.startswith("test") or local_part.startswith("fake"):
                    suspicious_reasons.append("Test/fake email prefix")
        else:
            warning_reasons.append("Missing email")

        if not _is_valid_phone(str(row["phone_digits"])):
            warning_reasons.append("Invalid or missing phone")

        missing_feats = [c for c in PRECALL_FEATURES if pd.isna(row[c])]
        if missing_feats:
            warning_reasons.append(f"Missing pre-call field(s): {', '.join(missing_feats)}")

        if suspicious_reasons:
            statuses.append("Suspicious")
            reasons_list.append("; ".join(suspicious_reasons + warning_reasons))
        elif warning_reasons:
            statuses.append("Warning")
            reasons_list.append("; ".join(warning_reasons))
        else:
            statuses.append("Clean")
            reasons_list.append("Passed all checks")

    df["quality_status"] = statuses
    df["quality_flags"] = reasons_list
    df = df.drop(columns=["phone_digits"])

    # Clean out-of-range numeric values to NaN for modeling safety after flagging
    df.loc[(df["age"] < 15) | (df["age"] > 70), "age"] = np.nan
    df.loc[(df["inquiry_hour"] < 0) | (df["inquiry_hour"] > 23), "inquiry_hour"] = np.nan
    df.loc[(df["days_to_next_batch"] < 0) | (df["days_to_next_batch"] > 180), "days_to_next_batch"] = np.nan

    if is_training:
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    report = CleaningReport(
        total_rows=len(df),
        clean_rows=int((df["quality_status"] == "Clean").sum()),
        warning_rows=int((df["quality_status"] == "Warning").sum()),
        suspicious_rows=int((df["quality_status"] == "Suspicious").sum()),
        dropped_leakage_cols=leakage_cols,
        dropped_target_col=dropped_target_col,
        auto_filled_metadata_cols=auto_filled,
        missing_value_counts=missing_value_counts,
        duplicate_lead_ids=int(dup_id_mask.sum()),
        duplicate_contacts=int(dup_contact_mask.sum()),
    )
    return df, report
