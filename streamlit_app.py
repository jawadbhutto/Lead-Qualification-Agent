"""
Advanced Streamlit interface for the Week 5 Lead Qualification Agent.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# PATHS
# =====================================================================

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import agent
import config
import tools
from utils import read_json


# =====================================================================
# PAGE CONFIG
# =====================================================================

st.set_page_config(
    page_title="Lead Qualification Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================================
# THEME
# =====================================================================

ACCENT = "#7C5CFF"
ACCENT_2 = "#22D3EE"
GOOD = "#34D399"
MED = "#FBBF24"
LOW = "#F87171"
BG = "#0B0F19"
CARD = "#141A29"

QUALITY_COLOR = {
    "Good Fit": GOOD,
    "Medium Fit": MED,
    "Low Fit": LOW,
}

st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            radial-gradient(
                1200px 600px at 10% -10%,
                rgba(124,92,255,.18),
                transparent
            ),
            radial-gradient(
                1000px 500px at 110% 10%,
                rgba(34,211,238,.12),
                transparent
            ),
            {BG};
    }}

    .hero {{
        padding: 1.5rem 1.7rem;
        border-radius: 20px;
        margin-bottom: 1.2rem;
        background:
            linear-gradient(
                135deg,
                rgba(124,92,255,.22),
                rgba(34,211,238,.10)
            );
        border: 1px solid rgba(124,92,255,.35);
    }}

    .card {{
        background: {CARD};
        border: 1px solid rgba(255,255,255,.07);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: .9rem;
    }}

    .chip {{
        display: inline-block;
        padding: .28rem .7rem;
        margin: .18rem;
        border-radius: 999px;
        font-size: .82rem;
        background: rgba(248,113,113,.14);
        color: #FCA5A5;
        border: 1px solid rgba(248,113,113,.35);
    }}

    .chip-ok {{
        background: rgba(52,211,153,.14);
        color: #6EE7B7;
        border-color: rgba(52,211,153,.35);
    }}

    .badge {{
        display: inline-block;
        padding: .35rem .9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: .9rem;
        color: #0B0F19;
    }}

    .trace-step {{
        padding: .5rem .8rem;
        border-radius: 10px;
        margin-bottom: .35rem;
        background: rgba(124,92,255,.08);
        border-left: 3px solid {ACCENT};
        font-size: .86rem;
        font-family: Consolas, monospace;
    }}

    .small {{
        opacity: .68;
        font-size: .82rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# SESSION STATE
# =====================================================================

SESSION_DEFAULTS = {
    "history": [],
    "current_result": None,
    "current_enquiry": "",
    "trace": [],
    "crm_note_version": 0,
    "last_run_mode": None,
    "last_approval": None,
    "batch_results": None,
}

for key, value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================================
# CALLBACKS
# =====================================================================

def load_sample_enquiry(enquiry: str):
    """
    Safely load a sample enquiry into the text_area widget.

    This callback executes before Streamlit renders the widget,
    so modifying enquiry_box here is safe.
    """
    st.session_state.enquiry_box = enquiry
    st.session_state.current_enquiry = enquiry

    # Clear previous result/trace.
    st.session_state.current_result = None
    st.session_state.trace = []

    # New CRM editor identity.
    st.session_state.crm_note_version += 1


# =====================================================================
# HELPERS
# =====================================================================

def trace_callback(event, payload):
    """Receive trace events from the agent."""
    st.session_state.trace.append(
        {
            "event": event,
            "payload": payload,
        }
    )


def render_trace(events):
    """Render agent trace."""
    if not events:
        return

    with st.expander(
        f"🔬 LangChain agent trace · {len(events)} events",
        expanded=False,
    ):
        for ev in events:
            event_name = ev.get("event", "unknown")
            payload = ev.get("payload", {})

            st.markdown(
                f"""
                <div class="trace-step">
                    <b>{event_name}</b>
                    · {json.dumps(payload, default=str)[:500]}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_gauge(score: int, quality: str):
    """Render lead score gauge."""
    color = QUALITY_COLOR.get(quality, ACCENT)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={
                "suffix": " / 100",
                "font": {"size": 34},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                },
                "bar": {
                    "color": color,
                    "thickness": 0.3,
                },
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {
                        "range": [0, 40],
                        "color": "rgba(248,113,113,.18)",
                    },
                    {
                        "range": [40, 70],
                        "color": "rgba(251,191,36,.18)",
                    },
                    {
                        "range": [70, 100],
                        "color": "rgba(52,211,153,.18)",
                    },
                ],
            },
        )
    )

    fig.update_layout(
        height=220,
        margin=dict(
            l=18,
            r=18,
            t=8,
            b=8,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5E7EB"},
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_chips(items):
    """Render missing information chips."""
    if not items:
        st.markdown(
            "<span class='chip chip-ok'>✓ nothing missing</span>",
            unsafe_allow_html=True,
        )
        return

    html = "".join(
        f"<span class='chip'>• {item}</span>"
        for item in items
    )

    st.markdown(
        html,
        unsafe_allow_html=True,
    )


def save_new_result(result, enquiry: str, mode: str):
    """
    Store the current analysis result.

    IMPORTANT:
    We DO NOT modify st.session_state.enquiry_box here because
    the widget has already been instantiated in the current run.
    """
    st.session_state.current_result = result
    st.session_state.current_enquiry = enquiry
    st.session_state.last_run_mode = mode

    # Critical fix:
    # new CRM widget key for every new analysis.
    st.session_state.crm_note_version += 1

    st.session_state.history.append(
        {
            "enquiry": enquiry,
            "output": result,
            "mode": mode,
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        }
    )


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True when the error looks like a Groq 429 error."""
    text = str(exc).lower()

    return (
        "429" in text
        or "rate limit" in text
        or "rate_limit_exceeded" in text
        or "tokens per minute" in text
        or "tpm" in text
    )


def run_agent_with_retry(
    enquiry: str,
    max_retries: int = 2,
):
    """
    Run LangChain agent with retry handling for Groq 429 errors.

    If retries are exhausted, raise the original exception so the
    caller can use deterministic fallback.
    """
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return agent.run_agent(
                enquiry,
                on_step=trace_callback,
            )

        except Exception as exc:
            last_error = exc

            if not is_rate_limit_error(exc):
                raise

            if attempt >= max_retries:
                raise

            # Progressive wait:
            # 1.5 seconds, then 3 seconds.
            wait_time = 1.5 * (2 ** attempt)

            st.info(
                f"Groq rate limit reached. "
                f"Retrying in {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)

    raise last_error


def clear_all_session():
    """Reset all Streamlit session data."""
    st.session_state.history = []
    st.session_state.current_result = None
    st.session_state.current_enquiry = ""
    st.session_state.trace = []
    st.session_state.crm_note_version = 0
    st.session_state.last_run_mode = None
    st.session_state.last_approval = None
    st.session_state.batch_results = None

    # Reset widget state only BEFORE the next widget render.
    if "enquiry_box" in st.session_state:
        st.session_state.enquiry_box = ""


# =====================================================================
# SIDEBAR
# =====================================================================

with st.sidebar:
    st.markdown("## ⚙️ Agent Settings")

    st.metric(
        "Model",
        config.MODEL_NAME,
    )

    st.caption(
        "LangChain create_agent + Groq JSON Schema tools"
    )

    st.caption(
        "Reasoning effort: medium"
    )

    key_ready = bool(
        config.GROQ_API_KEY
    )

    if key_ready:
        st.success(
            "GROQ_API_KEY loaded"
        )
    else:
        st.warning(
            "Add GROQ_API_KEY to .env"
        )

    # -------------------------------------------------------------
    # Connection test
    # -------------------------------------------------------------

    if st.button(
        "🔌 Test Groq connection",
        use_container_width=True,
    ):
        with st.spinner(
            "Testing connection..."
        ):
            try:
                status = agent.check_connectivity()
            except Exception as exc:
                status = {
                    "ok": False,
                    "error": str(exc),
                }

        if status.get("ok"):
            st.success(
                f"Connected: "
                f"{status.get('sample_reply', '')}"
            )
        else:
            st.error(
                status.get(
                    "error",
                    "Connection failed.",
                )
            )

    st.divider()

    st.caption(
        f"Session leads: "
        f"{len(st.session_state.history)}"
    )

    # -------------------------------------------------------------
    # Clear session
    # -------------------------------------------------------------

    if st.button(
        "🗑️ Clear session",
        use_container_width=True,
    ):
        clear_all_session()
        st.rerun()


# =====================================================================
# HEADER
# =====================================================================

st.markdown(
    """
    <div class='hero'>
        <h1>🎯 Lead Qualification Agent</h1>
        <p style='opacity:.86;margin-bottom:0'>
            A simple LangChain agent powered by Groq GPT-OSS 120B.
            Extract, classify, qualify, score, draft a CRM note,
            and require human approval before saving.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# TABS
# =====================================================================

(
    tab_analyze,
    tab_batch,
    tab_approved,
    tab_analytics,
) = st.tabs(
    [
        "🔍 Analyze",
        "📦 Batch",
        "✅ Approved Notes",
        "📊 Analytics",
    ]
)


# =====================================================================
# TAB 1 - ANALYZE
# =====================================================================

with tab_analyze:

    c_input, c_samples = st.columns(
        [3, 1]
    )

    # -----------------------------------------------------------------
    # SAMPLE LEADS
    # -----------------------------------------------------------------

    with c_samples:
        st.markdown(
            "##### Try a sample"
        )

        samples = read_json(
            config.SAMPLE_LEADS_PATH,
            [],
        )

        for i, sample in enumerate(
            samples[:8],
            1,
        ):
            label = (
                sample.get(
                    "label",
                    f"lead_{i}",
                )
                .replace("_", " ")
                .title()
            )

            st.button(
                f"{i}. {label}",
                key=f"sample_{i}",
                use_container_width=True,
                on_click=load_sample_enquiry,
                args=(
                    sample.get(
                        "enquiry",
                        "",
                    ),
                ),
            )

    # -----------------------------------------------------------------
    # INPUT
    # -----------------------------------------------------------------

    with c_input:

        enquiry = st.text_area(
            "Lead enquiry",
            height=170,
            placeholder=(
                "Paste a raw client enquiry here..."
            ),
            key="enquiry_box",
        )

        st.caption(
            f"Model: `{config.MODEL_NAME}` · "
            "LangChain agent · "
            "Pydantic validation · "
            "Python score"
        )

        analyze = st.button(
            "🚀 Analyze Lead",
            type="primary",
            use_container_width=True,
        )

    # -----------------------------------------------------------------
    # ANALYSIS
    # -----------------------------------------------------------------

    if analyze:

        enquiry = enquiry.strip()

        if not enquiry:
            st.error(
                "Please paste an enquiry first."
            )

        else:

            # Clear previous trace.
            st.session_state.trace = []

            progress = st.empty()

            steps = [
                "Validating enquiry",
                "Running LangChain agent",
                "Calling qualification tools",
                "Calculating deterministic score",
                "Normalizing final Pydantic output",
            ]

            result = None
            run_mode = "langchain_agent"

            # ---------------------------------------------------------
            # Progress
            # ---------------------------------------------------------

            for i, step in enumerate(
                steps,
                1,
            ):

                progress.markdown(
                    f"**{i}/{len(steps)} · {step}**"
                )

                # -----------------------------------------------------
                # Run actual agent
                # -----------------------------------------------------

                if i == 2:

                    try:
                        result = run_agent_with_retry(
                            enquiry
                        )

                    except Exception as exc:

                        run_mode = (
                            "deterministic_fallback"
                        )

                        st.warning(
                            f"LLM agent failed: {exc}. "
                            "Showing deterministic fallback."
                        )

                        try:
                            result = (
                                agent.run_rule_based_pipeline(
                                    enquiry
                                )
                            )

                        except Exception as fallback_exc:
                            st.error(
                                "Both the LLM agent and "
                                "deterministic fallback failed: "
                                f"{fallback_exc}"
                            )
                            result = None

                time.sleep(0.08)

            progress.empty()

            # ---------------------------------------------------------
            # Save result
            # ---------------------------------------------------------

            if result is not None:

                save_new_result(
                    result=result,
                    enquiry=enquiry,
                    mode=run_mode,
                )

                # IMPORTANT:
                # We do not modify enquiry_box here.
                #
                # It has already been rendered.
                #
                # The CRM editor gets a new key via crm_note_version.
                st.rerun()

    # -----------------------------------------------------------------
    # CURRENT RESULT
    # -----------------------------------------------------------------

    result = st.session_state.current_result

    if result:

        st.divider()

        render_trace(
            st.session_state.trace
        )

        left, right = st.columns(
            [1, 2]
        )

        # =============================================================
        # LEFT PANEL
        # =============================================================

        with left:

            st.markdown(
                "<div class='card'>",
                unsafe_allow_html=True,
            )

            render_gauge(
                result["lead_score"],
                result["lead_quality"],
            )

            color = QUALITY_COLOR.get(
                result["lead_quality"],
                ACCENT,
            )

            st.markdown(
                f"""
                <div style='text-align:center'>
                    <span
                        class='badge'
                        style='background:{color}'
                    >
                        {result['lead_quality']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

            # ---------------------------------------------------------
            # NEXT ACTION
            # ---------------------------------------------------------

            st.markdown(
                "<div class='card'>",
                unsafe_allow_html=True,
            )

            st.markdown(
                "**➡️ Recommended next action**"
            )

            st.info(
                result[
                    "recommended_next_action"
                ]
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

        # =============================================================
        # RIGHT PANEL
        # =============================================================

        with right:

            # ---------------------------------------------------------
            # DETAILS
            # ---------------------------------------------------------

            st.markdown(
                "<div class='card'>",
                unsafe_allow_html=True,
            )

            st.markdown(
                "**📇 Extracted details**"
            )

            a, b, c = st.columns(3)

            a.metric(
                "Lead",
                result.get(
                    "lead_name"
                )
                or "—",
            )

            b.metric(
                "Company",
                result.get(
                    "company"
                )
                or "—",
            )

            c.metric(
                "Industry",
                result.get(
                    "industry"
                )
                or "—",
            )

            d, e, f = st.columns(3)

            d.metric(
                "Location",
                result.get(
                    "location"
                )
                or "—",
            )

            e.metric(
                "Timeline",
                result.get(
                    "urgency"
                )
                or "—",
            )

            f.metric(
                "Budget",
                result.get(
                    "budget_available"
                )
                or "—",
            )

            st.markdown(
                f"**Requirement:** "
                f"{result.get('requirement') or '—'}"
            )

            st.markdown(
                f"**Service(s):** "
                f"{result.get('service_needed') or '—'}"
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

            # ---------------------------------------------------------
            # MISSING INFO
            # ---------------------------------------------------------

            st.markdown(
                "<div class='card'>",
                unsafe_allow_html=True,
            )

            st.markdown(
                "**❓ Missing information**"
            )

            render_chips(
                result.get(
                    "missing_information",
                    [],
                )
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

        # =============================================================
        # CRM NOTE
        # =============================================================

        st.markdown(
            "<div class='card'>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "**📝 CRM note** · edit before approval"
        )

        # -------------------------------------------------------------
        # CRITICAL FIX:
        #
        # Use a new widget key whenever a new enquiry is analyzed.
        # -------------------------------------------------------------

        crm_note_widget_key = (
            f"crm_note_edit_"
            f"{st.session_state.crm_note_version}"
        )

        edited_note = st.text_area(
            "CRM note",
            value=result.get(
                "crm_note",
                "",
            ),
            height=150,
            key=crm_note_widget_key,
            label_visibility="collapsed",
        )

        approve, reject, download = st.columns(
            3
        )

        # =============================================================
        # APPROVE
        # =============================================================

        if approve.button(
            "✅ Approve & Save",
            type="primary",
            use_container_width=True,
        ):

            payload = dict(result)

            # Use the human-edited CRM note.
            payload["crm_note"] = (
                edited_note
            )

            try:

                status = (
                    tools.human_approval_step(
                        payload,
                        approve=True,
                    )
                )

                st.session_state.last_approval = (
                    status
                )

                st.success(
                    status.get(
                        "message",
                        "CRM note approved and saved.",
                    )
                )

                st.balloons()

            except Exception as exc:

                st.error(
                    f"Could not save CRM note: {exc}"
                )

        # =============================================================
        # REJECT
        # =============================================================

        if reject.button(
            "🚫 Reject",
            use_container_width=True,
        ):

            try:

                status = (
                    tools.human_approval_step(
                        result,
                        approve=False,
                    )
                )

                st.session_state.last_approval = (
                    status
                )

                st.warning(
                    status.get(
                        "message",
                        "CRM note rejected.",
                    )
                )

            except Exception as exc:

                st.error(
                    f"Could not reject CRM note: {exc}"
                )

        # =============================================================
        # DOWNLOAD
        # =============================================================

        # IMPORTANT:
        # Download the CURRENT edited note.
        download_payload = dict(result)
        download_payload["crm_note"] = (
            edited_note
        )

        download.download_button(
            "⬇️ Download JSON",
            data=json.dumps(
                download_payload,
                indent=2,
                ensure_ascii=False,
            ),
            file_name="lead_result.json",
            mime="application/json",
            use_container_width=True,
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True,
        )

        # =============================================================
        # RAW OUTPUT
        # =============================================================

        with st.expander(
            "🧾 Raw structured output"
        ):
            raw_output = dict(result)
            raw_output["crm_note"] = (
                edited_note
            )

            st.json(raw_output)


# =====================================================================
# TAB 2 - BATCH
# =====================================================================

with tab_batch:

    st.markdown(
        "Process sample leads or upload your own JSON/CSV file."
    )

    source = st.radio(
        "Source",
        [
            "Sample leads",
            "Upload file",
        ],
        horizontal=True,
    )

    leads = []

    if source == "Sample leads":

        leads = read_json(
            config.SAMPLE_LEADS_PATH,
            [],
        )

    else:

        uploaded = st.file_uploader(
            "JSON list of {label, enquiry} "
            "or CSV with an enquiry column",
            type=["json", "csv"],
        )

        if uploaded:

            if uploaded.name.endswith(
                ".json"
            ):

                try:
                    leads = json.load(
                        uploaded
                    )

                except Exception as exc:
                    st.error(
                        f"Invalid JSON file: {exc}"
                    )

            else:

                try:
                    df_upload = pd.read_csv(
                        uploaded
                    )

                    if "enquiry" not in df_upload.columns:
                        st.error(
                            "CSV must contain an "
                            "'enquiry' column."
                        )

                    else:
                        leads = [
                            {
                                "label": f"row_{i + 1}",
                                "enquiry": row[
                                    "enquiry"
                                ],
                            }
                            for i, row
                            in df_upload.iterrows()
                        ]

                except Exception as exc:
                    st.error(
                        f"Could not read CSV: {exc}"
                    )

    st.caption(
        f"{len(leads)} lead(s) loaded"
    )

    # -----------------------------------------------------------------
    # Run batch
    # -----------------------------------------------------------------

    if st.button(
        "▶️ Run batch",
        type="primary",
        disabled=not leads,
    ):

        rows = []

        progress = st.progress(
            0,
            text="Starting...",
        )

        for i, lead in enumerate(
            leads,
            start=1,
        ):

            label = lead.get(
                "label",
                f"lead_{i}",
            )

            enquiry_text = lead.get(
                "enquiry",
                "",
            )

            progress.progress(
                i / len(leads),
                text=f"Processing {label}",
            )

            try:

                out = agent.run_agent(
                    enquiry_text
                )

                mode = (
                    "langchain_agent"
                )

            except Exception:

                out = (
                    agent.run_rule_based_pipeline(
                        enquiry_text
                    )
                )

                mode = (
                    "deterministic_fallback"
                )

            rows.append(
                {
                    "label": label,
                    **out,
                }
            )

            st.session_state.history.append(
                {
                    "enquiry": enquiry_text,
                    "output": out,
                    "mode": mode,
                    "timestamp": time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                }
            )

        progress.empty()

        st.session_state.batch_results = (
            rows
        )

    # -----------------------------------------------------------------
    # Display batch
    # -----------------------------------------------------------------

    batch = st.session_state.get(
        "batch_results"
    )

    if batch:

        df = pd.DataFrame(
            batch
        )

        if "lead_score" in df.columns:

            df = df.sort_values(
                "lead_score",
                ascending=False,
            )

        cols = [
            c
            for c in [
                "label",
                "industry",
                "service_needed",
                "lead_score",
                "lead_quality",
                "recommended_next_action",
            ]
            if c in df.columns
        ]

        st.dataframe(
            df[cols],
            use_container_width=True,
            hide_index=True,
        )

        a, b = st.columns(2)

        with a:

            st.plotly_chart(
                px.bar(
                    df,
                    x="label",
                    y="lead_score",
                    color="lead_quality",
                    title="Lead score by enquiry",
                    color_discrete_map=QUALITY_COLOR,
                ),
                use_container_width=True,
            )

        with b:

            st.plotly_chart(
                px.pie(
                    df,
                    names="lead_quality",
                    title="Quality mix",
                    hole=.55,
                    color="lead_quality",
                    color_discrete_map=QUALITY_COLOR,
                ),
                use_container_width=True,
            )

        st.download_button(
            "⬇️ Download batch JSON",
            json.dumps(
                batch,
                indent=2,
                ensure_ascii=False,
            ),
            "batch_results.json",
            "application/json",
            use_container_width=True,
        )


# =====================================================================
# TAB 3 - APPROVED NOTES
# =====================================================================

with tab_approved:

    approved = read_json(
        config.APPROVED_CRM_NOTES_PATH,
        [],
    )

    st.markdown(
        f"**{len(approved)}** approved CRM note(s)"
    )

    q = st.text_input(
        "🔎 Search approved notes"
    )

    if q:

        filtered = [
            item
            for item in approved
            if q.lower()
            in json.dumps(
                item
            ).lower()
        ]

    else:

        filtered = approved

    for item in reversed(
        filtered[-50:]
    ):

        quality = item.get(
            "lead_quality",
            "Low Fit",
        )

        st.markdown(
            "<div class='card'>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"**{item.get('company') or 'Unspecified company'}** "
            f"· {item.get('industry') or 'Unspecified industry'} "
            f"· {item.get('service_needed') or '—'}"
        )

        st.markdown(
            f"`{quality}` · "
            f"**{item.get('lead_score', 0)}/100**"
        )

        st.write(
            item.get(
                "crm_note",
                "",
            )
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True,
        )

    if approved:

        st.download_button(
            "⬇️ Download approved notes",
            json.dumps(
                approved,
                indent=2,
                ensure_ascii=False,
            ),
            "approved_crm_notes.json",
            "application/json",
            use_container_width=True,
        )


# =====================================================================
# TAB 4 - ANALYTICS
# =====================================================================

with tab_analytics:

    history = st.session_state.history

    if not history:

        st.info(
            "Process leads to populate analytics."
        )

    else:

        df = pd.DataFrame(
            [
                item["output"]
                for item in history
            ]
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Leads processed",
            len(df),
        )

        m2.metric(
            "Average score",
            f"{df['lead_score'].mean():.0f}",
        )

        m3.metric(
            "Good Fit",
            f"{(df['lead_quality'] == 'Good Fit').mean() * 100:.0f}%",
        )

        m4.metric(
            "Total score",
            int(
                df["lead_score"].sum()
            ),
        )

        a, b = st.columns(2)

        with a:

            st.plotly_chart(
                px.histogram(
                    df,
                    x="lead_score",
                    nbins=20,
                    title="Score distribution",
                ),
                use_container_width=True,
            )

        with b:

            st.plotly_chart(
                px.pie(
                    df,
                    names="lead_quality",
                    title="Quality mix",
                    hole=.5,
                    color="lead_quality",
                    color_discrete_map=QUALITY_COLOR,
                ),
                use_container_width=True,
            )

        if "service_needed" in df.columns:

            services = (
                df["service_needed"]
                .fillna("Unknown")
                .astype(str)
                .str.split(", ")
                .explode()
                .value_counts()
                .reset_index()
            )

            services.columns = [
                "service",
                "count",
            ]

            st.plotly_chart(
                px.bar(
                    services,
                    x="count",
                    y="service",
                    orientation="h",
                    title="Requested services",
                ),
                use_container_width=True,
            )

        with st.expander(
            "Session history"
        ):

            st.dataframe(
                df,
                use_container_width=True,
            )


# =====================================================================
# FOOTER
# =====================================================================

st.caption(
    "Lead Qualification Agent · "
    "LangChain tool-calling · "
    "GPT-OSS 120B · "
    "Pydantic validation · "
    "Python-only scoring · "
    "human approval gate"
)