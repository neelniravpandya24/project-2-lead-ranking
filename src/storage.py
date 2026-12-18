"""SQLite persistence for authentication, upload history, ranked leads, and counselor feedback."""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from src.cleaning import CleaningReport
from src.config import DB_PATH


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    if salt_hex is None:
        salt_hex = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        100_000,
    )
    return dk.hex(), salt_hex


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if missing and seed default demo counselor/admin accounts."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS upload_batches (
                batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                uploaded_at TEXT NOT NULL,
                uploaded_by TEXT NOT NULL,
                filename TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                clean_rows INTEGER NOT NULL,
                warning_rows INTEGER NOT NULL,
                suspicious_rows INTEGER NOT NULL,
                leakage_cols_dropped TEXT NOT NULL,
                model_used TEXT NOT NULL,
                drift_status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lead_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                rank INTEGER NOT NULL,
                lead_id TEXT NOT NULL,
                inquiry_date TEXT NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                course_interest TEXT NOT NULL,
                inquiry_channel TEXT NOT NULL,
                city_tier TEXT NOT NULL,
                work_status TEXT NOT NULL,
                join_probability REAL NOT NULL,
                join_probability_pct REAL NOT NULL,
                priority_tier TEXT NOT NULL,
                quality_status TEXT NOT NULL,
                quality_flags TEXT NOT NULL,
                reason_1 TEXT NOT NULL,
                reason_2 TEXT NOT NULL,
                reason_3 TEXT NOT NULL,
                feedback_status TEXT NOT NULL DEFAULT 'Pending',
                feedback_note TEXT NOT NULL DEFAULT '',
                feedback_by TEXT NOT NULL DEFAULT '',
                feedback_at TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (batch_id) REFERENCES upload_batches(batch_id)
            );
            """
        )

        existing = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if existing == 0:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            for uname, dname, role, pwd in [
                ("counselor", "Admissions Counselor", "Counselor", "counselor123"),
                ("admin", "Institute Admin", "Admin", "admin123"),
            ]:
                phash, salt = _hash_password(pwd)
                conn.execute(
                    "INSERT INTO users (username, display_name, role, password_hash, salt, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (uname, dname, role, phash, salt, now),
                )
        conn.commit()


def authenticate_user(
    username: str,
    password: str,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, str]]:
    """Verify username and password and return user profile dict if valid."""
    uname = username.strip().lower()
    if not uname or not password:
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT username, display_name, role, password_hash, salt FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
    if row is None:
        return None
    candidate_hash, _ = _hash_password(password, row["salt"])
    if hmac.compare_digest(candidate_hash, row["password_hash"]):
        return {
            "username": row["username"],
            "display_name": row["display_name"],
            "role": row["role"],
        }
    return None


def create_user(
    username: str,
    display_name: str,
    password: str,
    role: str = "Counselor",
    db_path: Path = DB_PATH,
) -> Tuple[bool, str]:
    """Register a new counselor account."""
    uname = username.strip().lower()
    if len(uname) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    phash, salt = _hash_password(password)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    try:
        with _connect(db_path) as conn:
            conn.execute(
                "INSERT INTO users (username, display_name, role, password_hash, salt, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (uname, display_name.strip() or uname, role, phash, salt, now),
            )
            conn.commit()
        return True, f"Account '{uname}' created. You can now sign in."
    except sqlite3.IntegrityError:
        return False, f"Username '{uname}' already exists."


def save_batch_predictions(
    uploaded_by: str,
    filename: str,
    ranked_df: pd.DataFrame,
    clean_report: CleaningReport,
    model_used: str,
    drift_status: str,
    db_path: Path = DB_PATH,
) -> int:
    """Persist an uploaded batch and its ranked lead predictions, returning batch_id."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    leakage_str = ", ".join(clean_report.dropped_leakage_cols) if clean_report.dropped_leakage_cols else "None"

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO upload_batches (
                uploaded_at, uploaded_by, filename, total_rows, clean_rows,
                warning_rows, suspicious_rows, leakage_cols_dropped, model_used, drift_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                uploaded_by,
                filename,
                clean_report.total_rows,
                clean_report.clean_rows,
                clean_report.warning_rows,
                clean_report.suspicious_rows,
                leakage_str,
                model_used,
                drift_status,
            ),
        )
        batch_id = int(cur.lastrowid)

        records = []
        for _, r in ranked_df.iterrows():
            records.append(
                (
                    batch_id,
                    int(r["rank"]),
                    str(r["lead_id"]),
                    str(r["inquiry_date"]),
                    str(r.get("full_name", "")),
                    str(r.get("email", "")),
                    str(r.get("phone", "")),
                    str(r.get("course_interest", "")),
                    str(r.get("inquiry_channel", "")),
                    str(r.get("city_tier", "")),
                    str(r.get("work_status", "")),
                    float(r["join_probability"]),
                    float(r["join_probability_pct"]),
                    str(r["priority_tier"]),
                    str(r["quality_status"]),
                    str(r["quality_flags"]),
                    str(r["reason_1"]),
                    str(r["reason_2"]),
                    str(r["reason_3"]),
                )
            )

        conn.executemany(
            """
            INSERT INTO lead_predictions (
                batch_id, rank, lead_id, inquiry_date, full_name, email, phone,
                course_interest, inquiry_channel, city_tier, work_status,
                join_probability, join_probability_pct, priority_tier,
                quality_status, quality_flags, reason_1, reason_2, reason_3
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return batch_id


def list_batches(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return upload history with live counselor feedback counts."""
    query = """
        SELECT
            b.batch_id,
            b.uploaded_at,
            b.uploaded_by,
            b.filename,
            b.total_rows,
            b.clean_rows,
            b.warning_rows,
            b.suspicious_rows,
            b.leakage_cols_dropped,
            b.model_used,
            b.drift_status,
            SUM(CASE WHEN p.feedback_status = 'Joined' THEN 1 ELSE 0 END) AS joined_count,
            SUM(CASE WHEN p.feedback_status = 'Not joined' THEN 1 ELSE 0 END) AS not_joined_count,
            SUM(CASE WHEN p.feedback_status = 'Pending' THEN 1 ELSE 0 END) AS pending_count
        FROM upload_batches b
        LEFT JOIN lead_predictions p ON b.batch_id = p.batch_id
        GROUP BY b.batch_id
        ORDER BY b.batch_id DESC
    """
    with _connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def get_batch_leads(batch_id: int, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch ranked leads and feedback status for a given batch."""
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM lead_predictions WHERE batch_id = ? ORDER BY rank ASC",
            conn,
            params=(int(batch_id),),
        )


def update_lead_feedback(
    prediction_row_id: int,
    status: str,
    note: str,
    feedback_by: str,
    db_path: Path = DB_PATH,
) -> None:
    """Save counselor feedback ('Joined', 'Not joined', or 'Pending') for a lead."""
    if status not in {"Pending", "Joined", "Not joined"}:
        raise ValueError(f"Unsupported feedback status: {status}")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE lead_predictions
            SET feedback_status = ?, feedback_note = ?, feedback_by = ?, feedback_at = ?
            WHERE id = ?
            """,
            (status, note.strip(), feedback_by, now, int(prediction_row_id)),
        )
        conn.commit()


def get_feedback_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Summarize counselor-verified outcomes across priority tiers."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT priority_tier, feedback_status FROM lead_predictions",
            conn,
        )
    if df.empty:
        return {"total_leads": 0, "reviewed": 0, "joined": 0, "not_joined": 0, "by_tier": pd.DataFrame()}

    reviewed_df = df[df["feedback_status"].isin(["Joined", "Not joined"])].copy()
    by_tier = pd.DataFrame()
    if not reviewed_df.empty:
        reviewed_df["is_joined"] = (reviewed_df["feedback_status"] == "Joined").astype(int)
        by_tier = (
            reviewed_df.groupby("priority_tier", as_index=False)
            .agg(
                Reviewed=("is_joined", "count"),
                Joined=("is_joined", "sum"),
                Observed_Join_Rate=("is_joined", "mean"),
            )
        )
        by_tier["Observed_Join_Rate"] = (by_tier["Observed_Join_Rate"] * 100).round(1)

    return {
        "total_leads": len(df),
        "reviewed": len(reviewed_df),
        "joined": int((reviewed_df["feedback_status"] == "Joined").sum()),
        "not_joined": int((reviewed_df["feedback_status"] == "Not joined").sum()),
        "by_tier": by_tier,
    }
