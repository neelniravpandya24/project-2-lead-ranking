"""Honestly labelled synthetic dataset generator for EasySkillOS Lead Ranking."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DRIFT_SAMPLE_PATH,
    SAMPLE_UPLOAD_PATH,
    TRAIN_DATA_PATH,
)

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Sneha", "Karthik", "Meera",
    "Siddharth", "Neha", "Arjun", "Pooja", "Rahul", "Divya", "Aditya", "Kavya",
    "Nikhil", "Ishita", "Manish", "Shreya", "Varun", "Riya", "Pranav", "Tanvi",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Kulkarni",
    "Mehta", "Singh", "Joshi", "Das", "Rao", "Bhat", "Kapoor", "Choudhary",
]

EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "proton.me"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _generate_base_leads(
    n_rows: int,
    seed: int,
    start_date: date,
    span_days: int,
    drifted: bool = False,
    include_target: bool = True,
    inject_dirty: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if drifted:
        channel_probs = [0.12, 0.42, 0.24, 0.14, 0.08]
        city_probs = [0.22, 0.43, 0.35]
        course_probs = [0.42, 0.24, 0.14, 0.20]
        fee_probs = [0.58, 0.42]
        days_low, days_high = 10, 45
    else:
        channel_probs = [0.24, 0.26, 0.22, 0.18, 0.10]
        city_probs = [0.45, 0.35, 0.20]
        course_probs = [0.30, 0.28, 0.22, 0.20]
        fee_probs = [0.34, 0.66]
        days_low, days_high = 1, 35

    channels = ["Referral", "Paid Social", "Organic Search", "Campus/Webinar", "Walk-in"]
    courses = ["Data Analytics", "Full-Stack Web", "AI & ML Engineering", "Cloud & DevOps"]
    educations = ["Bachelor's CS/IT", "Bachelor's Non-CS", "Master's", "Diploma / Student"]
    work_statuses = ["Final-Year Student", "Fresh Graduate", "Working Professional", "Career Switcher"]
    city_tiers = ["Tier 1", "Tier 2", "Tier 3"]
    batches = ["Weekend", "Weekday Morning", "Weekday Evening", "Self-Paced + Mentor"]
    fee_opts = ["Yes", "No"]
    campaigns = ["career_switch_2026", "campus_drive", "organic_seo", "alumni_ref", "brand_awareness"]

    inquiry_channel = rng.choice(channels, size=n_rows, p=channel_probs)
    course_interest = rng.choice(courses, size=n_rows, p=course_probs)
    education_level = rng.choice(educations, size=n_rows, p=[0.34, 0.28, 0.18, 0.20])
    work_status = rng.choice(work_statuses, size=n_rows, p=[0.24, 0.26, 0.32, 0.18])
    city_tier = rng.choice(city_tiers, size=n_rows, p=city_probs)
    preferred_batch = rng.choice(batches, size=n_rows, p=[0.38, 0.22, 0.28, 0.12])
    fee_assistance_needed = rng.choice(fee_opts, size=n_rows, p=fee_probs)
    utm_campaign = rng.choice(campaigns, size=n_rows, p=[0.28, 0.18, 0.24, 0.16, 0.14])

    age = np.clip(rng.normal(24.5, 4.2, size=n_rows).round().astype(int), 18, 46)
    days_to_next_batch = rng.integers(days_low, days_high + 1, size=n_rows)
    inquiry_hour = rng.choice(np.arange(7, 24), size=n_rows)
    prior_coding_exp_years = np.clip(
        np.where(
            work_status == "Working Professional",
            rng.gamma(2.0, 1.3, size=n_rows),
            rng.gamma(0.9, 0.8, size=n_rows),
        ).round(1),
        0.0,
        12.0,
    )
    inquiry_note_length = np.clip(
        rng.normal(95, 45, size=n_rows).round().astype(int),
        5,
        280,
    )

    date_offsets = rng.integers(0, max(span_days, 1), size=n_rows)
    inquiry_dates = [(start_date + timedelta(days=int(d))).isoformat() for d in date_offsets]

    first_names = rng.choice(FIRST_NAMES, size=n_rows)
    last_names = rng.choice(LAST_NAMES, size=n_rows)
    full_names = [f"{f} {l}" for f, l in zip(first_names, last_names)]
    emails = [
        f"{f.lower()}.{l.lower()}{int(rng.integers(10, 999))}@{rng.choice(EMAIL_DOMAINS)}"
        for f, l in zip(first_names, last_names)
    ]
    phones = [
        f"+919{rng.integers(100000000, 999999999)}" for _ in range(n_rows)
    ]
    lead_ids = [f"LD-{seed % 100:02d}-{i + 1001:04d}" for i in range(n_rows)]

    # Latent joining propensity (pre-call only, nonlinear interactions + realistic noise)
    logit = np.full(n_rows, -0.55, dtype=float)

    channel_effect = {
        "Referral": 1.15,
        "Walk-in": 0.95,
        "Campus/Webinar": 0.45,
        "Organic Search": 0.20,
        "Paid Social": -0.65,
    }
    logit += np.vectorize(channel_effect.get)(inquiry_channel)

    status_effect = {
        "Working Professional": 0.50,
        "Career Switcher": 0.35,
        "Fresh Graduate": 0.05,
        "Final-Year Student": -0.35,
    }
    logit += np.vectorize(status_effect.get)(work_status)

    course_effect = {
        "Data Analytics": 0.30,
        "Full-Stack Web": 0.20,
        "AI & ML Engineering": 0.15,
        "Cloud & DevOps": -0.05,
    }
    logit += np.vectorize(course_effect.get)(course_interest)

    # Urgency: batch starting soon boosts conversion
    logit += np.where(days_to_next_batch <= 7, 0.75, np.where(days_to_next_batch <= 14, 0.30, -0.45))

    # Detailed inquiry note indicates serious intent
    logit += np.where(inquiry_note_length >= 120, 0.65, np.where(inquiry_note_length <= 25, -0.70, 0.0))

    # Fee assistance slightly lowers immediate 14-day conversion unless referral/working
    logit += np.where(fee_assistance_needed == "Yes", -0.40, 0.20)

    # Working professionals strongly prefer Weekend / Evening
    logit += np.where(
        (work_status == "Working Professional") & np.isin(preferred_batch, ["Weekend", "Weekday Evening"]),
        0.55,
        0.0,
    )

    # Prime daytime/evening inquiries slightly higher intent than late-night impulse clicks
    logit += np.where((inquiry_hour >= 9) & (inquiry_hour <= 20), 0.25, -0.30)

    # Mild prior coding boost for AI & ML
    logit += np.where((course_interest == "AI & ML Engineering") & (prior_coding_exp_years >= 1.5), 0.45, 0.0)

    # Campaign lift
    logit += np.where(utm_campaign == "alumni_ref", 0.45, np.where(utm_campaign == "brand_awareness", -0.35, 0.0))

    # Realistic noise
    logit += rng.normal(0.0, 0.45, size=n_rows)
    probs = _sigmoid(logit)
    joined = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "lead_id": lead_ids,
            "inquiry_date": inquiry_dates,
            "full_name": full_names,
            "email": emails,
            "phone": phones,
            "age": age,
            "days_to_next_batch": days_to_next_batch,
            "inquiry_hour": inquiry_hour,
            "inquiry_note_length": inquiry_note_length,
            "prior_coding_exp_years": prior_coding_exp_years,
            "inquiry_channel": inquiry_channel,
            "course_interest": course_interest,
            "education_level": education_level,
            "work_status": work_status,
            "city_tier": city_tier,
            "preferred_batch": preferred_batch,
            "fee_assistance_needed": fee_assistance_needed,
            "utm_campaign": utm_campaign,
        }
    )

    if include_target:
        df["joined"] = joined

    if inject_dirty and n_rows >= 30:
        # Inject realistic dirty & suspicious records for cleaning/flagging demonstration
        df.loc[2, "age"] = 11  # Underage suspicious
        df.loc[5, "age"] = 84  # Outlier age
        df.loc[7, "email"] = "test.user@mailinator.com"  # Disposable email + test token
        df.loc[9, "full_name"] = "Test Asdf"
        df.loc[9, "phone"] = "12345"  # Invalid phone
        df.loc[11, "inquiry_note_length"] = np.nan
        df.loc[13, "city_tier"] = None
        df.loc[15, "inquiry_date"] = (date.today() + timedelta(days=30)).isoformat()  # Future date
        # Duplicate contact record
        df.loc[18, "email"] = df.loc[4, "email"]
        df.loc[18, "phone"] = df.loc[4, "phone"]
        if include_target:
            # Make suspicious synthetic test leads not join
            df.loc[[2, 7, 9], "joined"] = 0

    df = df.sort_values("inquiry_date").reset_index(drop=True)
    return df


def generate_all_datasets(force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate and persist training, sample upload, and drifted upload CSV datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if (
        not force
        and TRAIN_DATA_PATH.exists()
        and SAMPLE_UPLOAD_PATH.exists()
        and DRIFT_SAMPLE_PATH.exists()
    ):
        return (
            pd.read_csv(TRAIN_DATA_PATH),
            pd.read_csv(SAMPLE_UPLOAD_PATH),
            pd.read_csv(DRIFT_SAMPLE_PATH),
        )

    train_df = _generate_base_leads(
        n_rows=1800,
        seed=42,
        start_date=date(2026, 4, 1),
        span_days=220,
        drifted=False,
        include_target=True,
        inject_dirty=True,
    )

    sample_new_df = _generate_base_leads(
        n_rows=120,
        seed=2026,
        start_date=date(2026, 12, 1),
        span_days=16,
        drifted=False,
        include_target=False,
        inject_dirty=True,
    )
    # Include one accidental post-call column in sample_new_leads to verify leakage guard in demo
    sample_new_df["call_duration_sec"] = np.random.default_rng(7).integers(0, 600, size=len(sample_new_df))

    drifted_df = _generate_base_leads(
        n_rows=120,
        seed=9090,
        start_date=date(2026, 12, 1),
        span_days=16,
        drifted=True,
        include_target=False,
        inject_dirty=True,
    )

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    sample_new_df.to_csv(SAMPLE_UPLOAD_PATH, index=False)
    drifted_df.to_csv(DRIFT_SAMPLE_PATH, index=False)
    return train_df, sample_new_df, drifted_df


if __name__ == "__main__":
    tr, nw, dr = generate_all_datasets(force=True)
    print(f"Generated train={len(tr)}, sample_new={len(nw)}, drifted={len(dr)}")
