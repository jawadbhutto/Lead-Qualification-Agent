# Week 5 - Lead Qualification Agent

A simple **LangChain agent** that qualifies business leads using Groq's
`openai/gpt-oss-120b`, Pydantic validation, Python scoring logic, and an
advanced Streamlit interface.

## Features

- Groq `openai/gpt-oss-120b`
- LangChain `create_agent`
- LLM tools for extraction, service classification, missing information,
  next-action recommendation, and CRM-note generation
- Pydantic schemas for structured outputs and validation
- Deterministic Python lead scoring from 0-100
- Human approval before saving CRM notes
- Streamlit Analyze, Batch, Approved Notes, and Analytics tabs
- JSON/CSV export
- Local approved-note storage

## Project structure

```text
week-5-lead-qualification-agent/
├── README.md
├── requirements.txt
├── .env.example
├── streamlit_app.py
├── data/
│   └── sample_leads.json
├── outputs/
│   └── approved_crm_notes.json
├── src/
│   ├── main.py
│   ├── agent.py
│   ├── tools.py
│   ├── prompts.py
│   ├── config.py
│   └── utils.py
├── tests/
│   └── test_tools.py
└── docs/
    └── workflow.md
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Create `.env` from `.env.example` and set your Groq API key:

```env
GROQ_API_KEY=your-groq-api-key
```

## Run Streamlit

```bash
streamlit run streamlit_app.py
```

## Run CLI

```bash
python src/main.py "Hi, we are a real estate agency in Dubai and want WhatsApp automation for buyer leads."
```

## Run tests

```bash
pytest -q
```

## Workflow

```text
Lead enquiry received
→ Details extracted
→ Service classified
→ Missing information checked
→ Lead score calculated (Python)
→ Next action suggested
→ CRM note generated
→ Human approval requested
→ Approved note saved locally
```
