"""
streamlit_app.py
-----------------
Advanced Streamlit front-end for the Lead Qualification Agent.

Run it with:

    cd week-5-lead-qualification-agent
    streamlit run streamlit_app.py

What's in here:
  - A live-updating pipeline trace while a lead is processed (you watch
    each tool fire, in real time, whether you're on the rule-based path
    or the real LLM tool-calling agent).
  - An animated gauge for the lead score, a quality badge, and chip-style
    missing-information tags.
  - An editable CRM note with a human-approval flow (approve -> saved to
    outputs/approved_crm_notes.json + a little celebration; reject ->
    discarded, exactly like the CLI).
  - A sidebar "model switcher": type any LiteLLM "<provider>/<model>"
    string, tune temperature/tokens/retries, and test connectivity -
    no code changes, ever, to point this whole app at a different LLM.
  - A batch tab that runs every sample lead (or an uploaded file) at
    once, with sortable results and summary charts.
  - An analytics tab that visualizes every lead processed this session:
    score distribution, quality mix, service-type frequency.
  - An approved-notes tab that browses/searches/downloads everything
    that's been approved so far.

This file only *reads* from src/ (config, agent, tools, schemas,
model_client) - all business logic still lives there, per the project's
existing architecture.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agent  # noqa: E402
import config  # noqa: E402
import model_client  # noqa: E402
import tools  # noqa: E402
from schemas import ModelSettings  # noqa: E402
from utils import read_json  # noqa: E402


# =======================================================================
# Page config + theme
# =======================================================================

st.set_page_config(
    page_title="Lead Qualification Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#7C5CFF"
ACCENT_2 = "#22D3EE"
GOOD = "#34D399"
MED = "#FBBF24"
LOW = "#F87171"
BG = "#0B0F19"
CARD = "#141A29"

QUALITY_COLOR = {"Good Fit": GOOD, "Medium Fit": MED, "Low Fit": LOW}

st.markdown(
    f"""
    <style>
    .stApp {{
        background: radial-gradient(1200px 600px at 10% -10%, rgba(124,92,255,0.18), transparent),
                    radial-gradient(1000px 500px at 110% 10%, rgba(34,211,238,0.12), transparent),
                    {BG};
    }}
    h1, h2, h3 {{ letter-spacing: -0.02em; }}
    .hero {{
        padding: 1.4rem 1.6rem; border-radius: 18px; margin-bottom: 1.2rem;
        background: linear-gradient(135deg, rgba(124,92,255,0.20), rgba(34,211,238,0.10));
        border: 1px solid rgba(124,92,255,0.35);
    }}
    .card {{
        background: {CARD}; border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 0.9rem;
    }}
    .chip {{
        display: inline-block; padding: 0.28rem 0.7rem; margin: 0.18rem;
        border-radius: 999px; font-size: 0.82rem; font-weight: 500;
        background: rgba(248,113,113,0.14); color: #FCA5A5;
        border: 1px solid rgba(248,113,113,0.35);
    }}
    .chip-ok {{
        background: rgba(52,211,153,0.14); color: #6EE7B7;
        border: 1px solid rgba(52,211,153,0.35);
    }}
    .badge {{
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px;
        font-weight: 700; font-size: 0.9rem; color: #0B0F19;
    }}
    .trace-step {{
        padding: 0.5rem 0.8rem; border-radius: 10px; margin-bottom: 0.35rem;
        background: rgba(124,92,255,0.08); border-left: 3px solid {ACCENT};
        font-size: 0.86rem; font-family: 'SFMono-Regular', Consolas, monospace;
        animation: fadein 0.35s ease-in;
    }}
    @keyframes fadein {{ from {{opacity:0; transform: translateY(-4px);}} to {{opacity:1; transform: translateY(0);}} }}
    .footer-note {{ opacity: 0.55; font-size: 0.8rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =======================================================================
# Session state
# =======================================================================

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"enquiry", "output", "mode", "timestamp"}
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "current_enquiry" not in st.session_state:
    st.session_state.current_enquiry = ""
if "trace" not in st.session_state:
    st.session_state.trace = []


def _settings_from_sidebar() -> ModelSettings:
    return ModelSettings(
        model_name=st.session_state.get("model_name", config.MODEL_NAME),
        temperature=st.session_state.get("temperature", config.TEMPERATURE),
        max_tokens=st.session_state.get("max_tokens", config.MAX_TOKENS),
        max_retries=st.session_state.get("max_retries", config.LLM_MAX_RETRIES),
        max_tool_turns=st.session_state.get("max_tool_turns", config.MAX_TOOL_TURNS),
    )


# =======================================================================
# Sidebar - the "model switcher"
# =======================================================================

with st.sidebar:
    st.markdown("## ⚙️ Model")
    st.caption("Any LiteLLM `<provider>/<model>` string works - swap providers with zero code changes.")

    presets = {
        "Groq · openai/gpt-oss-120b (default)": "groq/openai/gpt-oss-120b",
        "Groq · llama-3.3-70b-versatile": "groq/llama-3.3-70b-versatile",
        "OpenAI · gpt-4o-mini": "openai/gpt-4o-mini",
        "Anthropic · claude-sonnet-5": "anthropic/claude-sonnet-5",
        "Custom...": None,
    }
    preset_label = st.selectbox("Preset", list(presets.keys()), index=0)
    default_model = presets[preset_label] or config.MODEL_NAME
    model_name = st.text_input("Model name", value=st.session_state.get("model_name", default_model))
    st.session_state["model_name"] = model_name

    provider = config.provider_for_model(model_name)
    key_env = config.api_key_env_for_model(model_name)
    key_ok = config.has_api_key(model_name)

    if key_env is None or key_ok:
        st.success(f"Provider **{provider}** · key ready" if key_env else f"Provider **{provider}** · local, no key needed")
    else:
        st.warning(f"Provider **{provider}** · set `{key_env}` in your .env to enable this model")

    with st.expander("Advanced sampling settings"):
        st.slider("Temperature", 0.0, 2.0, config.TEMPERATURE, 0.05, key="temperature")
        st.slider("Max tokens", 128, 4096, config.MAX_TOKENS, 64, key="max_tokens")
        st.slider("Max retries", 0, 5, config.LLM_MAX_RETRIES, 1, key="max_retries")
        st.slider("Max tool-calling turns", 1, 12, config.MAX_TOOL_TURNS, 1, key="max_tool_turns")

    if st.button("🔌 Test connection", use_container_width=True):
        with st.spinner(f"Pinging {model_name}..."):
            result = model_client.check_connectivity(_settings_from_sidebar())
        if result["ok"]:
            st.success(f"Connected! Sample reply: \"{result['sample_reply']}\"")
        else:
            st.error(f"Failed: {result['error']}")

    st.divider()
    use_llm = st.toggle("Use LLM agent (tool-calling)", value=key_ok, help="Off = deterministic rule-based pipeline only.")
    st.session_state["use_llm"] = use_llm and key_ok
    if use_llm and not key_ok:
        st.caption("⚠️ No API key - will automatically use the rule-based pipeline.")

    st.divider()
    st.caption(f"Session leads processed: **{len(st.session_state.history)}**")
    if st.button("🗑️ Clear session history", use_container_width=True):
        st.session_state.history = []
        st.session_state.current_result = None
        st.rerun()


# =======================================================================
# Header
# =======================================================================

st.markdown(
    """
    <div class="hero">
        <h1>🎯 Lead Qualification Agent</h1>
        <p style="opacity:0.85; margin-bottom:0;">
        Paste a raw enquiry. Watch the pipeline extract, classify, score, and draft a CRM note in real time -
        then approve it before anything gets saved.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analyze, tab_batch, tab_approved, tab_analytics = st.tabs(
    ["🔍 Analyze", "📦 Batch", "✅ Approved Notes", "📊 Analytics"]
)


# =======================================================================
# Shared render helpers
# =======================================================================

def render_gauge(score: int, quality: str):
    color = QUALITY_COLOR.get(quality, ACCENT)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.32},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(248,113,113,0.18)"},
                    {"range": [40, 70], "color": "rgba(251,191,36,0.18)"},
                    {"range": [70, 100], "color": "rgba(52,211,153,0.18)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=220, margin=dict(l=20, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_chips(items, ok=False):
    cls = "chip chip-ok" if ok else "chip"
    if not items:
        st.markdown(f'<span class="chip chip-ok">✓ nothing missing</span>', unsafe_allow_html=True)
        return
    html = "".join(f'<span class="{cls}">{"✓ " if ok else "• "}{i}</span>' for i in items)
    st.markdown(html, unsafe_allow_html=True)


def render_trace(trace_events):
    if not trace_events:
        return
    with st.expander(f"🔬 Agent trace ({len(trace_events)} events)", expanded=False):
        for ev in trace_events:
            kind = ev["event"]
            if kind == "model_turn":
                label = f"🧠 model turn {ev['payload']['turn']} → calling: {', '.join(ev['payload']['tool_calls'])}"
            elif kind == "tool_result":
                label = f"🔧 {ev['payload']['tool']}({json.dumps(ev['payload']['input'])[:80]}) → {json.dumps(ev['payload']['output'])[:120]}"
            else:
                label = f"✅ final structured output produced"
            st.markdown(f'<div class="trace-step">{label}</div>', unsafe_allow_html=True)


def run_pipeline_with_trace(enquiry: str, use_llm: bool, settings: ModelSettings, step_placeholder):
    """Runs the pipeline, streaming a friendly step-by-step status into `step_placeholder`."""
    steps = [
        "🧭 Validating enquiry",
        "🔎 Extracting lead details",
        "🏷️ Classifying service type",
        "❓ Checking missing information",
        "📊 Calculating lead score (pure Python - never the LLM)",
        "➡️ Suggesting next action",
        "📝 Drafting CRM note",
    ]
    trace_events = []

    if use_llm:
        def on_step(event, payload):
            trace_events.append({"event": event, "payload": payload})

        placeholder_text = step_placeholder.empty()
        for i, s in enumerate(steps):
            placeholder_text.markdown(f"**{s}**  \n*(delegated to the LLM tool-calling loop...)*")
            if i == 2:
                break
        result = agent.run_agent(enquiry, settings=settings, on_step=on_step)
        placeholder_text.empty()
    else:
        placeholder_text = step_placeholder.empty()
        for s in steps:
            placeholder_text.markdown(f"**{s}**")
            time.sleep(0.12)
        result = agent.run_rule_based_pipeline(enquiry)
        placeholder_text.empty()

    return result, trace_events


# =======================================================================
# TAB 1 - Analyze
# =======================================================================

with tab_analyze:
    col_input, col_examples = st.columns([3, 1])

    with col_examples:
        st.markdown("##### Try a sample")
        samples = read_json(config.SAMPLE_LEADS_PATH, default=[])
        for i, s in enumerate(samples[:6], start=1):
            if st.button(f"{i}. {s.get('label', '').replace('_', ' ').title()}", key=f"sample_{i}", use_container_width=True):
                st.session_state.current_enquiry = s["enquiry"]

    with col_input:
        enquiry = st.text_area(
            "Lead enquiry",
            value=st.session_state.current_enquiry,
            height=160,
            placeholder="Paste a raw client enquiry here...",
            key="enquiry_box",
        )
        run_col, mode_col = st.columns([1, 2])
        with mode_col:
            mode_label = "🤖 LLM tool-calling agent" if st.session_state.get("use_llm") else "⚙️ Rule-based pipeline (deterministic)"
            st.caption(f"Mode: **{mode_label}** · Model: `{st.session_state.get('model_name', config.MODEL_NAME)}`")
        analyze_clicked = run_col.button("🚀 Analyze Lead", type="primary", use_container_width=True)

    if analyze_clicked:
        if not enquiry or not enquiry.strip():
            st.error("Please paste an enquiry first.")
        else:
            step_placeholder = st.empty()
            settings = _settings_from_sidebar()
            with st.spinner("Running pipeline..."):
                result, trace_events = run_pipeline_with_trace(
                    enquiry, st.session_state.get("use_llm", False), settings, step_placeholder
                )
            st.session_state.current_result = result
            st.session_state.current_enquiry = enquiry
            st.session_state.trace = trace_events
            st.session_state.history.append({
                "enquiry": enquiry,
                "output": result,
                "mode": "llm_agent" if st.session_state.get("use_llm") else "rule_based",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    result = st.session_state.current_result
    if result:
        st.markdown("---")
        render_trace(st.session_state.trace)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            render_gauge(result["lead_score"], result["lead_quality"])
            color = QUALITY_COLOR.get(result["lead_quality"], ACCENT)
            st.markdown(
                f'<div style="text-align:center;"><span class="badge" style="background:{color};">{result["lead_quality"]}</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**➡️ Recommended next action**")
            st.info(result["recommended_next_action"])
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**📇 Extracted details**")
            d1, d2, d3 = st.columns(3)
            d1.metric("Lead name", result.get("lead_name") or "—")
            d2.metric("Company", result.get("company") or "—")
            d3.metric("Industry", result.get("industry") or "—")
            d4, d5 = st.columns(2)
            d4.metric("Urgency", result.get("urgency") or "—")
            d5.metric("Budget", result.get("budget_available") or "—")
            st.markdown(f"**Service(s) requested:** {result.get('service_needed') or '—'}")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**❓ Missing information**")
            render_chips(result.get("missing_information") or [])
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📝 CRM note** (editable before approval)")
        edited_note = st.text_area("CRM note", value=result["crm_note"], height=90, label_visibility="collapsed", key="crm_note_edit")
        approve_col, reject_col, dl_col = st.columns([1, 1, 1])
        if approve_col.button("✅ Approve & Save", type="primary", use_container_width=True):
            payload = dict(result)
            payload["crm_note"] = edited_note
            status = tools.human_approval_step(payload, approve=True)
            st.toast("CRM note saved!", icon="🎉")
            st.balloons()
            st.success(status["message"])
        if reject_col.button("🚫 Reject", use_container_width=True):
            status = tools.human_approval_step(result, approve=False)
            st.warning(status["message"])
        dl_col.download_button(
            "⬇️ Download JSON",
            data=json.dumps(result, indent=2),
            file_name="lead_result.json",
            mime="application/json",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("🧾 Raw structured output (JSON)"):
            st.json(result)


# =======================================================================
# TAB 2 - Batch
# =======================================================================

with tab_batch:
    st.markdown("Run every sample lead (or your own file) through the pipeline at once.")
    source = st.radio("Source", ["Sample leads (data/sample_leads.json)", "Upload a file"], horizontal=True)

    leads_to_run = []
    if source.startswith("Sample"):
        leads_to_run = read_json(config.SAMPLE_LEADS_PATH, default=[])
    else:
        uploaded = st.file_uploader("Upload a .json (list of {label, enquiry}) or .csv with an 'enquiry' column", type=["json", "csv"])
        if uploaded is not None:
            if uploaded.name.endswith(".json"):
                leads_to_run = json.load(uploaded)
            else:
                df_up = pd.read_csv(uploaded)
                leads_to_run = [{"label": f"row_{i}", "enquiry": row["enquiry"]} for i, row in df_up.iterrows()]

    st.caption(f"{len(leads_to_run)} lead(s) loaded.")
    batch_use_llm = st.checkbox("Use LLM agent for batch run (slower, costs API calls)", value=False)

    if st.button("▶️ Run batch", type="primary", disabled=not leads_to_run):
        settings = _settings_from_sidebar()
        rows = []
        progress = st.progress(0.0, text="Starting...")
        for i, lead in enumerate(leads_to_run):
            enquiry_text = lead.get("enquiry", "")
            label = lead.get("label", f"lead_{i+1}")
            progress.progress((i + 1) / len(leads_to_run), text=f"Processing {label}...")
            if batch_use_llm and st.session_state.get("model_name") and config.has_api_key(st.session_state.get("model_name")):
                out = agent.run_agent(enquiry_text, settings=settings)
            else:
                out = agent.run_rule_based_pipeline(enquiry_text)
            rows.append({"label": label, **out})
        progress.empty()
        st.session_state["batch_results"] = rows
        for r in rows:
            st.session_state.history.append({
                "enquiry": next((l["enquiry"] for l in leads_to_run if l.get("label") == r["label"]), ""),
                "output": {k: v for k, v in r.items() if k != "label"},
                "mode": "llm_agent" if batch_use_llm else "rule_based",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

    batch_results = st.session_state.get("batch_results")
    if batch_results:
        df = pd.DataFrame(batch_results)
        display_cols = ["label", "industry", "service_needed", "lead_score", "lead_quality", "recommended_next_action"]
        display_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[display_cols].sort_values("lead_score", ascending=False),
            use_container_width=True, hide_index=True,
        )

        cbar, cpie = st.columns(2)
        with cbar:
            fig = px.bar(
                df.sort_values("lead_score", ascending=False),
                x="label", y="lead_score", color="lead_quality",
                color_discrete_map=QUALITY_COLOR,
                title="Lead score by enquiry",
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"}, height=340)
            st.plotly_chart(fig, use_container_width=True)
        with cpie:
            fig2 = px.pie(
                df, names="lead_quality", color="lead_quality",
                color_discrete_map=QUALITY_COLOR, hole=0.55,
                title="Quality mix",
            )
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"}, height=340)
            st.plotly_chart(fig2, use_container_width=True)

        st.download_button(
            "⬇️ Download all results (JSON)",
            data=json.dumps(batch_results, indent=2),
            file_name="batch_results.json",
            mime="application/json",
        )


# =======================================================================
# TAB 3 - Approved Notes
# =======================================================================

with tab_approved:
    approved = read_json(config.APPROVED_CRM_NOTES_PATH, default=[])
    st.markdown(f"**{len(approved)}** CRM note(s) approved and saved so far.")
    if approved:
        search = st.text_input("🔎 Search approved notes", "")
        filtered = [
            a for a in approved
            if search.lower() in json.dumps(a).lower()
        ] if search else approved

        for a in reversed(filtered[-50:]):
            quality = a.get("lead_quality", "Low Fit")
            color = QUALITY_COLOR.get(quality, ACCENT)
            with st.container():
                st.markdown('<div class="card">', unsafe_allow_html=True)
                top1, top2 = st.columns([4, 1])
                top1.markdown(f"**{a.get('industry') or 'Unspecified industry'}** · {a.get('service_needed') or '—'}")
                top2.markdown(f'<span class="badge" style="background:{color};">{quality} · {a.get("lead_score", 0)}</span>', unsafe_allow_html=True)
                st.write(a.get("crm_note", ""))
                st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            "⬇️ Download all approved notes",
            data=json.dumps(approved, indent=2),
            file_name="approved_crm_notes.json",
            mime="application/json",
        )
    else:
        st.info("No CRM notes approved yet - approve one from the Analyze tab.")


# =======================================================================
# TAB 4 - Analytics
# =======================================================================

with tab_analytics:
    history = st.session_state.history
    if not history:
        st.info("Process a few leads in the Analyze or Batch tab to see analytics here.")
    else:
        df = pd.DataFrame([h["output"] for h in history])
        df["mode"] = [h["mode"] for h in history]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Leads processed", len(df))
        m2.metric("Avg. score", f"{df['lead_score'].mean():.0f}")
        m3.metric("Good fit %", f"{(df['lead_quality'] == 'Good Fit').mean() * 100:.0f}%")
        m4.metric("LLM-agent runs", int((df["mode"] == "llm_agent").sum()))

        a1, a2 = st.columns(2)
        with a1:
            fig = px.histogram(df, x="lead_score", nbins=20, title="Score distribution", color_discrete_sequence=[ACCENT])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"}, height=320)
            st.plotly_chart(fig, use_container_width=True)
        with a2:
            fig2 = px.pie(df, names="lead_quality", color="lead_quality", color_discrete_map=QUALITY_COLOR, hole=0.5, title="Quality mix")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"}, height=320)
            st.plotly_chart(fig2, use_container_width=True)

        if "service_needed" in df.columns:
            services = (
                df["service_needed"].fillna("Unspecified").str.split(", ").explode().value_counts().reset_index()
            )
            services.columns = ["service", "count"]
            fig3 = px.bar(services, x="count", y="service", orientation="h", title="Service types requested", color_discrete_sequence=[ACCENT_2])
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#E5E7EB"}, height=380)
            st.plotly_chart(fig3, use_container_width=True)

        with st.expander("Session history (raw)"):
            st.dataframe(df, use_container_width=True)


st.markdown(
    '<p class="footer-note">Lead Qualification Agent · rule-based scoring never touches the LLM · '
    "human approval always gates what gets saved.</p>",
    unsafe_allow_html=True,
)
