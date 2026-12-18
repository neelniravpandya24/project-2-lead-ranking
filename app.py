"""Streamlit web application for EasySkillOS Project 2: Who is most likely to join?"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.cleaning import inspect_and_clean_leads
from src.config import (
    DRIFT_SAMPLE_PATH,
    PRECALL_FEATURES,
    PREDICTION_MOMENT,
    PREDICTION_WINDOW_DAYS,
    SAMPLE_UPLOAD_PATH,
    TARGET_COL,
)
from src.data_generator import generate_all_datasets
from src.governance import compute_data_drift, compute_fairness_checks, get_model_card
from src.modeling import load_or_train_bundle, score_and_rank_leads, train_and_save_models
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

st.set_page_config(
    page_title="EasySkillOS | Who is Most Likely to Join?",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def bootstrap_app():
    init_db()
    train_df, _, _ = generate_all_datasets(force=False)
    bundle = load_or_train_bundle(train_df)
    return bundle


def render_auth_screen() -> None:
    st.title("🎓 EasySkillOS — Lead Ranking Assistant")
    st.caption(
        f"Predicts which inquiries are most likely to enroll (`{TARGET_COL} = 1`) within "
        f"**{PREDICTION_WINDOW_DAYS} days** using **pre-call intake data only**."
    )

    col1, col2 = st.columns([1.1, 1], gap="large")
    with col1:
        st.subheader("Sign In")
        with st.form("signin_form"):
            username = st.text_input("Username", placeholder="counselor")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Sign In", type="primary")
            if submitted:
                user = authenticate_user(username, password)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        st.info(
            "**Demo Accounts**\n"
            "- Counselor: `counselor` / `counselor123`\n"
            "- Admin: `admin` / `admin123`"
        )

    with col2:
        st.subheader("Create Counselor Account")
        with st.form("signup_form"):
            new_user = st.text_input("Choose Username")
            new_name = st.text_input("Display Name")
            new_pw = st.text_input("Password (min 6 chars)", type="password")
            reg_submitted = st.form_submit_button("Create Account")
            if reg_submitted:
                ok, msg = create_user(new_user, new_name, new_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)


def _render_upload_and_rank(bundle) -> None:
    st.header("1. Upload & Rank Leads")
    st.write(
        "Upload a pre-call inquiry CSV to clean records, block post-call leakage, "
        "flag suspicious rows, and rank leads by 14-day joining probability."
    )

    source_col, info_col = st.columns([1.4, 1])
    with source_col:
        uploaded_file = st.file_uploader(
            "Upload Inquiry CSV",
            type=["csv"],
            help="Must contain pre-call inquiry fields. Any post-call columns are automatically blocked.",
        )
        btn_c1, btn_c2 = st.columns(2)
        if btn_c1.button("Load Sample Leads (Clean + Noisy + Leakage Test)"):
            st.session_state["sample_choice"] = ("sample_new_leads.csv", str(SAMPLE_UPLOAD_PATH))
        if btn_c2.button("Load Drifted Sample Leads (Drift Alert Test)"):
            st.session_state["sample_choice"] = ("sample_drifted_leads.csv", str(DRIFT_SAMPLE_PATH))

    with info_col:
        with st.expander("Expected Pre-Call CSV Columns", expanded=False):
            st.write("**Identifiers / Contact (optional auto-filled if absent):** `lead_id`, `inquiry_date`, `full_name`, `email`, `phone`")
            st.write("**Required Pre-Call Features:**")
            st.code(", ".join(PRECALL_FEATURES), language="text")

    raw_df = None
    filename = None

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            filename = uploaded_file.name
            st.session_state.pop("sample_choice", None)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            return
    elif "sample_choice" in st.session_state:
        filename, path_str = st.session_state["sample_choice"]
        raw_df = pd.read_csv(path_str)
        st.caption(f"Loaded built-in synthetic sample: `{filename}`")

    if raw_df is None:
        st.info("Upload a CSV or click one of the sample buttons above to rank leads.")
        return

    try:
        cleaned_df, clean_report = inspect_and_clean_leads(raw_df, is_training=False)
    except ValueError as exc:
        st.error(f"Schema validation failed: {exc}")
        return

    # Leakage Guard Banner
    if clean_report.dropped_leakage_cols or clean_report.dropped_target_col:
        blocked = list(clean_report.dropped_leakage_cols)
        if clean_report.dropped_target_col:
            blocked.append(TARGET_COL)
        st.warning(
            f"🛡️ **Pre-Call Leakage Guard Triggered:** Dropped disallowed column(s) before scoring: "
            f"`{', '.join(blocked)}`"
        )
    else:
        st.success("🛡️ **Pre-Call Leakage Guard Passed:** No post-call columns detected.")

    # Drift Check
    drift_df, drift_summary = compute_data_drift(bundle.training_reference_df, cleaned_df)
    st.session_state["latest_drift_df"] = drift_df
    st.session_state["latest_drift_summary"] = drift_summary

    if drift_summary["overall_status"] == "High Drift Alert":
        st.error(
            f"⚠️ **Data-Drift Alert (Max PSI = {drift_summary['max_psi']}):** "
            f"Severe distribution shift detected in `{', '.join(drift_summary['severe_features'])}`. "
            "Model calibration may be affected; review the Governance & Drift tab."
        )
    elif drift_summary["overall_status"] == "Moderate Drift Warning":
        st.warning(
            f"⚠️ **Moderate Data Drift (Max PSI = {drift_summary['max_psi']}):** "
            f"Noticeable shift in `{', '.join(drift_summary['moderate_features'])}`."
        )
    else:
        st.info(f"📊 **Data-Drift Check:** Distribution looks stable (Max PSI = {drift_summary['max_psi']}).")

    # Data Cleaning & Quality Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Leads", clean_report.total_rows)
    m2.metric("Clean", clean_report.clean_rows)
    m3.metric("Warnings", clean_report.warning_rows)
    m4.metric("Suspicious Flagged", clean_report.suspicious_rows)

    ranked_df = score_and_rank_leads(bundle, cleaned_df)

    # Save batch once per distinct upload/sample signature
    upload_sig = f"{filename}:{len(raw_df)}:{clean_report.suspicious_rows}:{drift_summary['max_psi']}"
    if st.session_state.get("last_saved_sig") != upload_sig:
        batch_id = save_batch_predictions(
            uploaded_by=st.session_state["user"]["username"],
            filename=filename or "uploaded.csv",
            ranked_df=ranked_df,
            clean_report=clean_report,
            model_used=bundle.active_model_name,
            drift_status=drift_summary["overall_status"],
        )
        st.session_state["last_saved_sig"] = upload_sig
        st.session_state["active_batch_id"] = batch_id
        st.toast(f"Saved batch #{batch_id} to Upload History.", icon="✅")

    # Filters
    f_col1, f_col2, f_col3 = st.columns([1, 1, 1.2])
    priority_filter = f_col1.multiselect(
        "Filter Priority Tier",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    quality_filter = f_col2.multiselect(
        "Filter Quality Status",
        options=["Clean", "Warning", "Suspicious"],
        default=["Clean", "Warning", "Suspicious"],
    )
    search_q = f_col3.text_input("Search by Lead ID or Name", placeholder="e.g., LD- or Aarav")

    view_df = ranked_df[
        ranked_df["priority_tier"].isin(priority_filter)
        & ranked_df["quality_status"].isin(quality_filter)
    ].copy()
    if search_q.strip():
        q = search_q.strip().lower()
        view_df = view_df[
            view_df["lead_id"].astype(str).str.lower().str.contains(q, na=False)
            | view_df["full_name"].astype(str).str.lower().str.contains(q, na=False)
        ]

    display_cols = [
        "rank",
        "lead_id",
        "full_name",
        "course_interest",
        "inquiry_channel",
        "join_probability_pct",
        "priority_tier",
        "quality_status",
        "reason_1",
        "reason_2",
        "reason_3",
        "quality_flags",
    ]

    st.subheader("Ranked Leads (Highest Joining Likelihood First)")
    st.dataframe(view_df[display_cols], width="stretch", hide_index=True)

    # Single-lead reason card
    if not view_df.empty:
        with st.expander("🔍 Inspect Single Lead Top-3 Reasons & Contact Details", expanded=True):
            options = [
                f"#{int(r['rank'])} | {r['lead_id']} — {r['full_name']} ({r['join_probability_pct']}%)"
                for _, r in view_df.iterrows()
            ]
            selected = st.selectbox("Select a lead", options)
            sel_idx = options.index(selected)
            lead_row = view_df.iloc[sel_idx]

            lc1, lc2 = st.columns([1, 1.5])
            with lc1:
                st.markdown(f"**Lead ID:** `{lead_row['lead_id']}`")
                st.markdown(f"**Name:** {lead_row['full_name']}")
                st.markdown(f"**Email:** {lead_row['email'] or 'N/A'}")
                st.markdown(f"**Phone:** {lead_row['phone'] or 'N/A'}")
                st.markdown(
                    f"**Priority:** `{lead_row['priority_tier']}` "
                    f"({lead_row['join_probability_pct']}% probability)"
                )
                st.markdown(f"**Data Quality:** `{lead_row['quality_status']}` — {lead_row['quality_flags']}")
            with lc2:
                st.markdown("**Top 3 Pre-Call Reasons:**")
                st.markdown(f"1. {lead_row['reason_1']}")
                st.markdown(f"2. {lead_row['reason_2']}")
                st.markdown(f"3. {lead_row['reason_3']}")

    csv_bytes = ranked_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Ranked Results (CSV)",
        data=csv_bytes,
        file_name=f"ranked_{filename or 'leads.csv'}",
        mime="text/csv",
        type="primary",
    )


def _render_counselor_feedback() -> None:
    st.header("2. Counselor Feedback (Joined / Not joined)")
    st.write(
        "Record real 14-day outcomes after contacting leads. Tracking outcomes helps validate "
        "whether High-priority leads convert better than Medium/Low leads."
    )

    batches_df = list_batches()
    if batches_df.empty:
        st.info("No uploaded batches yet. Rank a CSV in the first tab to begin logging feedback.")
        return

    summary = get_feedback_summary()
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Total Tracked Leads", summary["total_leads"])
    sc2.metric("Outcomes Logged", summary["reviewed"])
    sc3.metric("Joined", summary["joined"])
    sc4.metric("Not Joined", summary["not_joined"])

    if not summary["by_tier"].empty:
        st.subheader("Observed Join Rate by Predicted Priority Tier")
        st.dataframe(summary["by_tier"], width="stretch", hide_index=True)

    batch_options = [
        f"Batch #{int(r['batch_id'])} — {r['filename']} ({r['uploaded_at']}, {int(r['total_rows'])} leads)"
        for _, r in batches_df.iterrows()
    ]
    default_idx = 0
    if "active_batch_id" in st.session_state:
        for idx, (_, r) in enumerate(batches_df.iterrows()):
            if int(r["batch_id"]) == int(st.session_state["active_batch_id"]):
                default_idx = idx
                break

    selected_label = st.selectbox("Select Batch to Review", batch_options, index=default_idx)
    sel_batch_id = int(batches_df.iloc[batch_options.index(selected_label)]["batch_id"])

    leads_df = get_batch_leads(sel_batch_id)
    if leads_df.empty:
        st.warning("No leads stored for this batch.")
        return

    edit_cols = [
        "id",
        "rank",
        "lead_id",
        "full_name",
        "course_interest",
        "join_probability_pct",
        "priority_tier",
        "quality_status",
        "feedback_status",
        "feedback_note",
    ]
    editable_df = leads_df[edit_cols].copy()

    st.caption("Update `feedback_status` (`Pending`, `Joined`, `Not joined`) and optional `feedback_note`, then click Save.")
    edited = st.data_editor(
        editable_df,
        width="stretch",
        hide_index=True,
        disabled=[
            "id",
            "rank",
            "lead_id",
            "full_name",
            "course_interest",
            "join_probability_pct",
            "priority_tier",
            "quality_status",
        ],
        column_config={
            "id": st.column_config.NumberColumn("Row ID", width="small"),
            "feedback_status": st.column_config.SelectboxColumn(
                "Counselor Outcome",
                options=["Pending", "Joined", "Not joined"],
                required=True,
            ),
            "feedback_note": st.column_config.TextColumn("Counselor Note", max_chars=200),
        },
        key=f"feedback_editor_{sel_batch_id}",
    )

    if st.button("💾 Save Feedback Changes", type="primary"):
        changes = 0
        user_name = st.session_state["user"]["username"]
        for orig, new in zip(editable_df.itertuples(index=False), edited.itertuples(index=False)):
            if orig.feedback_status != new.feedback_status or orig.feedback_note != new.feedback_note:
                update_lead_feedback(
                    prediction_row_id=int(new.id),
                    status=str(new.feedback_status),
                    note=str(new.feedback_note or ""),
                    feedback_by=user_name,
                )
                changes += 1
        if changes > 0:
            st.success(f"Saved feedback for {changes} lead(s).")
            st.rerun()
        else:
            st.info("No feedback changes detected.")


def _render_upload_history() -> None:
    st.header("3. Upload History")
    batches_df = list_batches()
    if batches_df.empty:
        st.info("No upload batches recorded yet.")
        return

    st.dataframe(batches_df, width="stretch", hide_index=True)

    batch_ids = batches_df["batch_id"].tolist()
    chosen_id = st.selectbox("Inspect or Download Past Batch", batch_ids)
    batch_leads = get_batch_leads(int(chosen_id))
    if not batch_leads.empty:
        st.dataframe(
            batch_leads[
                [
                    "rank",
                    "lead_id",
                    "full_name",
                    "course_interest",
                    "join_probability_pct",
                    "priority_tier",
                    "quality_status",
                    "feedback_status",
                    "reason_1",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            label=f"⬇️ Download Batch #{chosen_id} CSV",
            data=batch_leads.to_csv(index=False).encode("utf-8"),
            file_name=f"batch_{chosen_id}_leads.csv",
            mime="text/csv",
        )


def _render_governance(bundle) -> None:
    st.header("4. Model Comparison, Card, Fairness & Drift")
    card = get_model_card(bundle)

    # 1. Baseline vs Better Model Comparison
    st.subheader("Baseline vs. Better Model (Chronological Validation Split)")
    ts = card["training_summary"]
    st.caption(
        f"Train window: {ts['train_date_min']} to {ts['train_date_max']} ({ts['train_rows']} rows, "
        f"join rate {ts['train_join_rate']*100:.1f}%) | "
        f"Validation window: {ts['val_date_min']} to {ts['val_date_max']} ({ts['val_rows']} rows, "
        f"join rate {ts['val_join_rate']*100:.1f}%)"
    )

    metrics_df = pd.DataFrame(card["metrics"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["roc_auc", "pr_auc", "f1", "top_30_capture"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        range_y=[0, 1],
        title="Validation Performance: Baseline vs. Better Model",
    )
    st.plotly_chart(fig, width="stretch")

    # 2. Model Card & Limitations
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model Card")
        st.markdown(f"- **Active Deployed Model:** `{card['active_model']}`")
        st.markdown(f"- **Baseline Model:** `{card['baseline_model']}`")
        st.markdown(f"- **Target Definition:** {card['target_definition']}")
        st.markdown(f"- **Prediction Moment:** {card['prediction_moment']}")
        st.markdown(f"- **Data Origin:** {card['data_origin']}")
        st.markdown(f"- **Intended Use:** {card['intended_use']}")
        st.markdown(f"- **Out-of-Scope Use:** {card['out_of_scope_use']}")
    with c2:
        st.subheader("Known Limitations")
        for lim in card["limitations"]:
            st.markdown(f"- {lim}")
        st.markdown(
            f"**Blocked Post-Call Columns (Sample):** `{', '.join(card['blocked_leakage_examples'])}`"
        )

    if st.button("🔄 Retrain Models from Training CSV"):
        train_df, _, _ = generate_all_datasets(force=False)
        train_and_save_models(train_df, save=True)
        st.cache_resource.clear()
        st.success("Models retrained and saved.")
        st.rerun()

    st.divider()

    # 3. Fairness Checks
    st.subheader("Subgroup Fairness Checks (Validation Split)")
    fairness_df, fairness_summary = compute_fairness_checks(bundle.validation_eval_df)
    st.dataframe(fairness_summary, width="stretch", hide_index=True)
    with st.expander("Detailed Subgroup Breakdown"):
        st.dataframe(fairness_df, width="stretch", hide_index=True)

    st.divider()

    # 4. Data-Drift Warning Monitor
    st.subheader("Data-Drift Monitor (Population Stability Index)")
    st.caption("PSI < 0.10: Stable | 0.10–0.25: Moderate Drift | >= 0.25: Severe Drift")
    if "latest_drift_df" in st.session_state:
        d_sum = st.session_state["latest_drift_summary"]
        st.markdown(
            f"**Latest Uploaded Batch Status:** `{d_sum['overall_status']}` "
            f"(Max PSI = `{d_sum['max_psi']}`, Batch rows = `{d_sum['batch_size']}`)"
        )
        st.dataframe(st.session_state["latest_drift_df"], width="stretch", hide_index=True)
    else:
        st.info("Upload or load a lead batch in Tab 1 to view feature-by-feature drift against the training baseline.")


def main() -> None:
    bundle = bootstrap_app()

    if "user" not in st.session_state:
        render_auth_screen()
        return

    user = st.session_state["user"]
    with st.sidebar:
        st.markdown(f"### 👤 {user['display_name']}")
        st.caption(f"Role: `{user['role']}` | User: `{user['username']}`")
        if st.button("Sign Out"):
            st.session_state.clear()
            st.rerun()
        st.divider()
        st.markdown("**App Scope**")
        st.caption(
            f"Target: `Joined` within {PREDICTION_WINDOW_DAYS} days\n\n"
            f"Moment: {PREDICTION_MOMENT}\n\n"
            f"Active Model: `{bundle.active_model_name}`"
        )

    st.title("🎓 Who is Most Likely to Join? — Lead Ranking App")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📤 Upload & Rank Leads",
            "📝 Counselor Feedback",
            "🗂️ Upload History",
            "📊 Model Card, Fairness & Drift",
        ]
    )

    with tab1:
        _render_upload_and_rank(bundle)
    with tab2:
        _render_counselor_feedback()
    with tab3:
        _render_upload_history()
    with tab4:
        _render_governance(bundle)


if __name__ == "__main__":
    main()
