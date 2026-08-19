"""Advanced Streamlit interface for the Week 5 Lead Qualification Agent."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import agent
import config
import tools
from utils import read_json

st.set_page_config(page_title="Lead Qualification Agent", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

ACCENT = "#7C5CFF"
ACCENT_2 = "#22D3EE"
GOOD = "#34D399"
MED = "#FBBF24"
LOW = "#F87171"
BG = "#0B0F19"
CARD = "#141A29"
QUALITY_COLOR = {"Good Fit": GOOD, "Medium Fit": MED, "Low Fit": LOW}

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, rgba(124,92,255,.18), transparent), radial-gradient(1000px 500px at 110% 10%, rgba(34,211,238,.12), transparent), {BG}; }}
.hero {{ padding:1.5rem 1.7rem; border-radius:20px; margin-bottom:1.2rem; background:linear-gradient(135deg,rgba(124,92,255,.22),rgba(34,211,238,.10)); border:1px solid rgba(124,92,255,.35); }}
.card {{ background:{CARD}; border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:1rem 1.2rem; margin-bottom:.9rem; }}
.chip {{ display:inline-block; padding:.28rem .7rem; margin:.18rem; border-radius:999px; font-size:.82rem; background:rgba(248,113,113,.14); color:#FCA5A5; border:1px solid rgba(248,113,113,.35); }}
.chip-ok {{ background:rgba(52,211,153,.14); color:#6EE7B7; border-color:rgba(52,211,153,.35); }}
.badge {{ display:inline-block; padding:.35rem .9rem; border-radius:999px; font-weight:700; font-size:.9rem; color:#0B0F19; }}
.trace-step {{ padding:.5rem .8rem; border-radius:10px; margin-bottom:.35rem; background:rgba(124,92,255,.08); border-left:3px solid {ACCENT}; font-size:.86rem; font-family:Consolas,monospace; }}
.small {{ opacity:.68; font-size:.82rem; }}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "current_enquiry" not in st.session_state:
    st.session_state.current_enquiry = ""
if "trace" not in st.session_state:
    st.session_state.trace = []


def trace_callback(event, payload):
    st.session_state.trace.append({"event": event, "payload": payload})


def render_trace(events):
    if not events:
        return
    with st.expander(f"🔬 LangChain agent trace · {len(events)} events", expanded=False):
        for ev in events:
            st.markdown(f"<div class='trace-step'><b>{ev['event']}</b> · {json.dumps(ev['payload'], default=str)[:500]}</div>", unsafe_allow_html=True)


def render_gauge(score, quality):
    c = QUALITY_COLOR.get(quality, ACCENT)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix":" / 100", "font":{"size":34}}, gauge={
        "axis":{"range":[0,100]}, "bar":{"color":c, "thickness":.3}, "bgcolor":"rgba(0,0,0,0)",
        "steps":[{"range":[0,40],"color":"rgba(248,113,113,.18)"},{"range":[40,70],"color":"rgba(251,191,36,.18)"},{"range":[70,100],"color":"rgba(52,211,153,.18)"}]
    }))
    fig.update_layout(height=220, margin=dict(l=18,r=18,t=8,b=8), paper_bgcolor="rgba(0,0,0,0)", font={"color":"#E5E7EB"})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})


def render_chips(items):
    if not items:
        st.markdown("<span class='chip chip-ok'>✓ nothing missing</span>", unsafe_allow_html=True)
        return
    st.markdown("".join(f"<span class='chip'>• {x}</span>" for x in items), unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## ⚙️ Agent Settings")
    st.metric("Model", config.MODEL_NAME)
    st.caption("LangChain create_agent + Groq JSON Schema tools")
    st.caption("Reasoning effort: medium")
    key_ready = bool(config.GROQ_API_KEY)
    st.success("GROQ_API_KEY loaded" if key_ready else "Add GROQ_API_KEY to .env")
    if st.button("🔌 Test Groq connection", use_container_width=True):
        with st.spinner("Testing connection..."):
            status = agent.check_connectivity()
        if status["ok"]:
            st.success(f"Connected: {status['sample_reply']}")
        else:
            st.error(status["error"])
    st.divider()
    st.caption(f"Session leads: {len(st.session_state.history)}")
    if st.button("🗑️ Clear session", use_container_width=True):
        st.session_state.history = []
        st.session_state.current_result = None
        st.session_state.trace = []
        st.rerun()

st.markdown("""
<div class='hero'>
<h1>🎯 Lead Qualification Agent</h1>
<p style='opacity:.86;margin-bottom:0'>A simple LangChain agent powered by Groq GPT-OSS 120B. Extract, classify, qualify, score, draft a CRM note, and require human approval before saving.</p>
</div>
""", unsafe_allow_html=True)

tab_analyze, tab_batch, tab_approved, tab_analytics = st.tabs(["🔍 Analyze", "📦 Batch", "✅ Approved Notes", "📊 Analytics"])

with tab_analyze:
    c_input, c_samples = st.columns([3,1])
    with c_samples:
        st.markdown("##### Try a sample")
        samples = read_json(config.SAMPLE_LEADS_PATH, [])
        for i, sample in enumerate(samples[:8], 1):
            label = sample.get("label", f"lead_{i}").replace("_", " ").title()
            if st.button(f"{i}. {label}", key=f"sample_{i}", use_container_width=True):
                st.session_state.current_enquiry = sample.get("enquiry", "")
    with c_input:
        enquiry = st.text_area("Lead enquiry", value=st.session_state.current_enquiry, height=170, placeholder="Paste a raw client enquiry here...")
        st.caption(f"Model: `{config.MODEL_NAME}` · LangChain agent · Pydantic validation · Python score")
        analyze = st.button("🚀 Analyze Lead", type="primary", use_container_width=True)

    if analyze:
        if not enquiry.strip():
            st.error("Please paste an enquiry first.")
        else:
            st.session_state.trace = []
            progress = st.empty()
            steps = ["Validating enquiry", "Running LangChain agent", "Calling qualification tools", "Calculating deterministic score", "Normalizing final Pydantic output"]
            for i, step in enumerate(steps, 1):
                progress.markdown(f"**{i}/{len(steps)} · {step}**")
                if i == 2:
                    try:
                        result = agent.run_agent(enquiry, on_step=trace_callback)
                    except Exception as exc:
                        st.warning(f"LLM agent failed: {exc}. Showing deterministic fallback.")
                        result = agent.run_rule_based_pipeline(enquiry)
                time.sleep(.08)
            progress.empty()
            st.session_state.current_result = result
            st.session_state.current_enquiry = enquiry
            st.session_state.history.append({"enquiry": enquiry, "output": result, "mode": "langchain_agent", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    result = st.session_state.current_result
    if result:
        st.divider()
        render_trace(st.session_state.trace)
        left, right = st.columns([1,2])
        with left:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_gauge(result["lead_score"], result["lead_quality"])
            color = QUALITY_COLOR.get(result["lead_quality"], ACCENT)
            st.markdown(f"<div style='text-align:center'><span class='badge' style='background:{color}'>{result['lead_quality']}</span></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**➡️ Recommended next action**")
            st.info(result["recommended_next_action"])
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**📇 Extracted details**")
            a,b,c = st.columns(3)
            a.metric("Lead", result.get("lead_name") or "—")
            b.metric("Company", result.get("company") or "—")
            c.metric("Industry", result.get("industry") or "—")
            d,e,f = st.columns(3)
            d.metric("Location", result.get("location") or "—")
            e.metric("Timeline", result.get("urgency") or "—")
            f.metric("Budget", result.get("budget_available") or "—")
            st.markdown(f"**Requirement:** {result.get('requirement') or '—'}")
            st.markdown(f"**Service(s):** {result.get('service_needed') or '—'}")
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**❓ Missing information**")
            render_chips(result.get("missing_information", []))
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**📝 CRM note** · edit before approval")
        edited_note = st.text_area("CRM note", value=result["crm_note"], height=150, key="crm_note_edit", label_visibility="collapsed")
        approve, reject, download = st.columns(3)
        if approve.button("✅ Approve & Save", type="primary", use_container_width=True):
            payload = dict(result)
            payload["crm_note"] = edited_note
            status = tools.human_approval_step(payload, approve=True)
            st.success(status["message"])
            st.balloons()
        if reject.button("🚫 Reject", use_container_width=True):
            st.warning(tools.human_approval_step(result, approve=False)["message"])
        download.download_button("⬇️ Download JSON", data=json.dumps(result, indent=2), file_name="lead_result.json", mime="application/json", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        with st.expander("🧾 Raw structured output"):
            st.json(result)

with tab_batch:
    st.markdown("Process sample leads or upload your own JSON/CSV file.")
    source = st.radio("Source", ["Sample leads", "Upload file"], horizontal=True)
    leads = read_json(config.SAMPLE_LEADS_PATH, []) if source == "Sample leads" else []
    if source == "Upload file":
        uploaded = st.file_uploader("JSON list of {label, enquiry} or CSV with an enquiry column", type=["json", "csv"])
        if uploaded:
            if uploaded.name.endswith(".json"):
                leads = json.load(uploaded)
            else:
                df_upload = pd.read_csv(uploaded)
                leads = [{"label": f"row_{i+1}", "enquiry": row["enquiry"]} for i, row in df_upload.iterrows()]
    st.caption(f"{len(leads)} lead(s) loaded")
    if st.button("▶️ Run batch", type="primary", disabled=not leads):
        rows = []
        progress = st.progress(0, text="Starting...")
        for i, lead in enumerate(leads):
            progress.progress((i+1)/len(leads), text=f"Processing {lead.get('label', i+1)}")
            try:
                out = agent.run_agent(lead.get("enquiry", ""))
            except Exception:
                out = agent.run_rule_based_pipeline(lead.get("enquiry", ""))
            rows.append({"label": lead.get("label", f"lead_{i+1}"), **out})
        progress.empty()
        st.session_state.batch_results = rows
        for row in rows:
            st.session_state.history.append({"enquiry":"", "output":row, "mode":"langchain_agent", "timestamp":time.strftime("%Y-%m-%d %H:%M:%S")})
    batch = st.session_state.get("batch_results")
    if batch:
        df = pd.DataFrame(batch).sort_values("lead_score", ascending=False)
        cols = [c for c in ["label","industry","service_needed","lead_score","lead_quality","recommended_next_action"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
        a,b = st.columns(2)
        with a:
            st.plotly_chart(px.bar(df, x="label", y="lead_score", color="lead_quality", title="Lead score by enquiry", color_discrete_map=QUALITY_COLOR), use_container_width=True)
        with b:
            st.plotly_chart(px.pie(df, names="lead_quality", values=None, title="Quality mix", hole=.55, color="lead_quality", color_discrete_map=QUALITY_COLOR), use_container_width=True)
        st.download_button("⬇️ Download batch JSON", json.dumps(batch, indent=2), "batch_results.json", "application/json", use_container_width=True)

with tab_approved:
    approved = read_json(config.APPROVED_CRM_NOTES_PATH, [])
    st.markdown(f"**{len(approved)}** approved CRM note(s)")
    q = st.text_input("🔎 Search approved notes")
    filtered = [x for x in approved if q.lower() in json.dumps(x).lower()] if q else approved
    for item in reversed(filtered[-50:]):
        quality = item.get("lead_quality", "Low Fit")
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"**{item.get('company') or 'Unspecified company'}** · {item.get('industry') or 'Unspecified industry'} · {item.get('service_needed') or '—'}")
        st.markdown(f"`{quality}` · **{item.get('lead_score',0)}/100**")
        st.write(item.get("crm_note", ""))
        st.markdown("</div>", unsafe_allow_html=True)
    if approved:
        st.download_button("⬇️ Download approved notes", json.dumps(approved, indent=2), "approved_crm_notes.json", "application/json", use_container_width=True)

with tab_analytics:
    history = st.session_state.history
    if not history:
        st.info("Process leads to populate analytics.")
    else:
        df = pd.DataFrame([x["output"] for x in history])
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Leads processed", len(df))
        m2.metric("Average score", f"{df['lead_score'].mean():.0f}")
        m3.metric("Good Fit", f"{(df['lead_quality']=='Good Fit').mean()*100:.0f}%")
        m4.metric("Total score", int(df["lead_score"].sum()))
        a,b = st.columns(2)
        with a:
            st.plotly_chart(px.histogram(df, x="lead_score", nbins=20, title="Score distribution"), use_container_width=True)
        with b:
            st.plotly_chart(px.pie(df, names="lead_quality", title="Quality mix", hole=.5, color="lead_quality", color_discrete_map=QUALITY_COLOR), use_container_width=True)
        if "service_needed" in df:
            services = df["service_needed"].fillna("Unknown").str.split(", ").explode().value_counts().reset_index()
            services.columns = ["service","count"]
            st.plotly_chart(px.bar(services, x="count", y="service", orientation="h", title="Requested services"), use_container_width=True)
        with st.expander("Session history"):
            st.dataframe(df, use_container_width=True)

st.caption("Lead Qualification Agent · LangChain tool-calling · GPT-OSS 120B · Pydantic validation · Python-only scoring · human approval gate")
