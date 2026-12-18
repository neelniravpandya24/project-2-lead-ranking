"""Configuration, schema definitions, and pre-call leakage guardrails."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "app_data.db"

TRAIN_DATA_PATH = DATA_DIR / "training_leads.csv"
SAMPLE_UPLOAD_PATH = DATA_DIR / "sample_new_leads.csv"
DRIFT_SAMPLE_PATH = DATA_DIR / "sample_drifted_leads.csv"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "lead_ranking_bundle.joblib"

TARGET_COL = "joined"
PREDICTION_WINDOW_DAYS = 14
PREDICTION_MOMENT = "T0 (Pre-first-call, immediately after inquiry submission)"

ID_COL = "lead_id"
DATE_COL = "inquiry_date"
CONTACT_COLS = ["full_name", "email", "phone"]

PRECALL_NUMERIC_COLS = [
    "age",
    "days_to_next_batch",
    "inquiry_hour",
    "inquiry_note_length",
    "prior_coding_exp_years",
]

PRECALL_CATEGORICAL_COLS = [
    "inquiry_channel",
    "course_interest",
    "education_level",
    "work_status",
    "city_tier",
    "preferred_batch",
    "fee_assistance_needed",
    "utm_campaign",
]

PRECALL_FEATURES = PRECALL_NUMERIC_COLS + PRECALL_CATEGORICAL_COLS
REQUIRED_INFERENCE_COLS = [ID_COL, DATE_COL] + CONTACT_COLS + PRECALL_FEATURES

# Any post-call or post-enrollment columns that must NEVER enter pre-call modeling.
BANNED_POSTCALL_COLS = {
    "call_duration_sec",
    "call_duration",
    "counselor_notes",
    "counselor_rating",
    "counselor_assigned",
    "follow_up_count",
    "followups",
    "demo_attended",
    "demo_score",
    "discount_offered",
    "scholarship_approved",
    "call_outcome",
    "whatsapp_replies",
    "email_replies_post_call",
    "admission_date",
    "enrollment_fee_paid",
    "payment_status",
}

PRIORITY_HIGH_THRESHOLD = 0.60
PRIORITY_MEDIUM_THRESHOLD = 0.35

SUBGROUP_COLS_FOR_FAIRNESS = ["city_tier", "work_status", "inquiry_channel"]

FEATURE_DISPLAY_NAMES = {
    "age": "Applicant age",
    "days_to_next_batch": "Days until next batch starts",
    "inquiry_hour": "Inquiry submission hour",
    "inquiry_note_length": "Inquiry message detail length",
    "prior_coding_exp_years": "Prior technical experience (years)",
    "inquiry_channel": "Inquiry channel",
    "course_interest": "Target course",
    "education_level": "Education background",
    "work_status": "Current work/study status",
    "city_tier": "City tier",
    "preferred_batch": "Preferred batch schedule",
    "fee_assistance_needed": "Fee assistance / EMI interest",
    "utm_campaign": "Marketing campaign",
}

DISPOSABLE_EMAIL_DOMAINS = {
    "mailinator.com",
    "tempmail.com",
    "yopmail.com",
    "guerrillamail.com",
    "10minutemail.com",
    "fakeinbox.com",
}

SUSPICIOUS_NAME_TOKENS = {"test", "asdf", "qwerty", "dummy", "fake", "na", "none", "xyz", "abc"}
