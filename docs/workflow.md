# Workflow

## Architecture

This project uses a **simple LangChain agent** with Groq's
`openai/gpt-oss-120b` model. LangChain's `create_agent` manages the model/tool
loop. The tools use Pydantic schemas for structured validation.

```text
Lead enquiry
    ↓
LangChain Agent (ChatGroq)
    ├── extract_lead_details        → LLM + Pydantic
    ├── classify_service_type       → LLM + Pydantic
    ├── check_missing_information   → LLM + Pydantic
    ├── calculate_lead_score        → Python only
    ├── suggest_next_action         → LLM + Pydantic
    └── create_mock_crm_note        → LLM + Pydantic
    ↓
Final normalized Pydantic output
    ↓
Human approval
    ├── Approved → outputs/approved_crm_notes.json
    └── Rejected → not saved
```

## Why the score is Python-only

The score is computed by fixed rules in `tools.calculate_lead_score()`.
The agent can call the score tool, but the model does not calculate or invent
numeric scores. This makes scoring deterministic and auditable.

## Human approval

The Streamlit UI shows the generated CRM note in an editable box. Nothing is
written to the approved-notes file until the user clicks **Approve & Save**.
Rejected notes are not persisted.

## LangChain agent

The project uses the current LangChain v1 `create_agent` interface with
`ChatGroq`. The agent is intentionally simple: it receives the enquiry,
chooses the available tools, and stops when it can provide a final result.
