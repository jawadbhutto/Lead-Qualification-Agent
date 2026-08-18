# Lead Qualification Agent

**Week 5 - Tool Calling & Simple AI Agents** (Generative AI Internship Track, MASK AI)

A mock lead-qualification system that reads a client enquiry and, using a
combination of an LLM (Claude) and plain Python functions ("tools"),
extracts details, classifies the service requested, flags missing
information, scores the lead, recommends a next action, drafts a CRM
note, and asks a human to approve it before saving anything.

> This is a learning project. It does **not** connect to a real CRM, use
> real client data, or store any real company credentials.

## What tool calling means

Tool calling (function calling) lets an LLM go beyond generating text: it
can request that a specific, developer-defined function be run, with
specific arguments, and get the real result back before continuing its
answer. That's what separates an **agent** from a plain chatbot - an
agent can decide *when* to use a tool instead of just talking about the
topic. See [`docs/workflow.md`](docs/workflow.md) for a full explanation
and the exact pipeline this project uses.

## What the agent does

1. Reads an incoming lead enquiry (free text).
2. Extracts lead name, company, industry, location, requirement,
   timeline, and budget.
3. Classifies which service categor(y/ies) the lead is asking about.
4. Identifies information still missing before a real proposal could be sent.
5. Calculates a lead score (0-100) using fixed, explainable Python logic
   - never the LLM.
6. Suggests the best next action.
7. Drafts a short CRM-style note.
8. Asks a human to approve the note before saving it locally.

## Technologies used

- Python 3.10+
- [Anthropic API](https://docs.claude.com) (`anthropic` Python SDK) - real tool-calling agent
- `python-dotenv` for local environment variables
- `pytest` for tests
- No external frameworks (no LangChain/etc) - the agent loop is written directly against the Claude Messages API so the tool-calling mechanics are visible and easy to follow.

## Project structure

```
week-5-lead-qualification-agent/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   └── sample_leads.json
├── outputs/
│   ├── approved_crm_notes.json
│   └── evaluation_results.md
├── src/
│   ├── main.py        # CLI entry point
│   ├── agent.py        # pipeline + Claude tool-calling loop
│   ├── tools.py        # the 7 individual tools (pure Python)
│   ├── prompts.py       # prompt templates for the LLM parts
│   ├── config.py        # env vars, paths, scoring weights
│   └── utils.py         # JSON I/O, required-keys enforcement
├── tests/
│   └── test_tools.py
└── docs/
    └── workflow.md
```

## Setup instructions

```bash
# from the project root
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Environment variable setup

```bash
cp .env.example .env
# then edit .env and add your own key:
# ANTHROPIC_API_KEY=sk-ant-...
```

The app works **without** an API key - it automatically falls back to the
rule-based pipeline (see [Known limitations](#known-limitations)) and
logs a note explaining it's doing so. This means the tools, tests, and
sample leads can all be reviewed with zero API cost.

## How to run the application

```bash
cd src

# Day 2 demo: call each tool manually, one at a time
python main.py --demo

# Interactive: paste an enquiry, get a JSON result, approve/reject on screen
python main.py

# Run one sample lead from data/sample_leads.json (1-indexed)
python main.py --sample 1

# Run every sample lead, no LLM, auto-approved (used to build the evaluation results)
python main.py --all-samples --no-llm

# Force the rule-based pipeline even if an API key is set
python main.py --no-llm
```

Run the tests:

```bash
# from the project root
python -m pytest tests/ -v
```

## Sample input and sample output

**Input:**

> Hi, we run a real estate agency in Dubai. We are missing many buyer
> leads because our team responds late on WhatsApp and calls. We want an
> AI system that can reply quickly, qualify leads, and book appointments.
> We are looking to start within the next month.

**Output** (`python main.py --sample 1 --no-llm --auto-approve`):

```json
{
  "lead_name": null,
  "company": null,
  "industry": "Real Estate",
  "service_needed": "WhatsApp Automation, CRM Automation",
  "urgency": "Within next month",
  "budget_available": null,
  "missing_information": [
    "Lead name",
    "Company name",
    "Budget range",
    "Current CRM or communication tools",
    "Expected lead volume",
    "Number of users / team size",
    "Decision-maker confirmation"
  ],
  "lead_score": 85,
  "lead_quality": "Good Fit",
  "recommended_next_action": "Ask discovery questions and schedule a consultation call",
  "crm_note": "Potential real estate lead interested in whatsapp automation, crm automation. Missing lead name, company name, budget range, and other details. Recommended next step: ask discovery questions and schedule a consultation call."
}
```

## Tool descriptions

| Tool / Function | Purpose | Expected output |
|---|---|---|
| `extract_lead_details` | Extract basic details from the enquiry. | Lead name, company, industry, location, requirement, timeline, budget. Missing values are `null`. |
| `classify_service_type` | Identify the service categor(y/ies) requested. | One or more of: AI Voice Agent, WhatsApp Automation, RAG Chatbot, CRM Automation, Workflow Automation, Dashboard / Reporting, Custom Software, or Unknown / Other. |
| `check_missing_information` | Identify what's still needed before a proposal. | A list of missing fields (budget, timeline, current tools, lead volume, team size, decision-maker). |
| `calculate_lead_score` | Score the lead 0-100 with plain Python logic. | `{lead_score, lead_quality, breakdown}`. |
| `suggest_next_action` | Recommend the best next step. | One of: ask for missing details, schedule discovery call, send basic proposal, send portfolio/examples, reject/deprioritize, request technical requirements. |
| `create_mock_crm_note` | Write a CRM-style summary note. | A short paragraph: summary, problem, missing info, next step. |
| `human_approval_step` | Gate saving behind human approval. | Saves to `outputs/approved_crm_notes.json` if approved; saves nothing if rejected. |

## Lead scoring logic

Scoring is **always** plain Python (`tools.calculate_lead_score`) - never
the LLM - so behavior is predictable and explainable.

| Factor | Points |
|---|---|
| Clear business problem | 20 |
| Relevant industry or use case | 20 |
| Clear requirement | 20 |
| Timeline mentioned | 15 |
| Budget mentioned | 15 |
| Tools or integrations mentioned | 10 |

| Score range | Lead quality |
|---|---|
| 0-39 | Low Fit |
| 40-69 | Medium Fit |
| 70-100 | Good Fit |

## Human approval flow

See [`docs/workflow.md`](docs/workflow.md#human-approval-flow) for the
full explanation. In short: every processed lead's CRM note is shown to
a human before it's saved. Approved notes go to
`outputs/approved_crm_notes.json`; rejected notes are discarded and
never written to disk.

## Evaluation results summary

15 sample leads were run through the pipeline and manually reviewed. See
[`outputs/evaluation_results.md`](outputs/evaluation_results.md) for the
full table. Headline numbers:

- 15/15 outputs contained every required key.
- 14/15 leads got a correct service-type classification (one keyword-matching gap found and documented).
- 0/15 outputs contained hallucinated (invented) information.

## Known limitations

- **Rule-based extraction/classification is keyword-based**, not true
  language understanding. It can miss phrasing that doesn't match its
  keyword lists (see the healthcare example in the evaluation results).
  The LLM-connected agent (`run_agent()`) is expected to handle this
  kind of phrasing better, but wasn't used to *generate* the scoring
  logic itself, by design.
- **Location, name, and company extraction use simple patterns**
  (e.g. "My name is ...", a short list of known cities). Enquiries
  phrased very differently may not be picked up.
- **No persistence between runs beyond the approved-notes file** - there
  is no real database, and `outputs/approved_crm_notes.json` is just a
  flat JSON list, appropriate for a mock/demo system, not production.
- **The LLM path assumes the `anthropic` package and a valid API key.**
  Without them, everything still works via the rule-based fallback, but
  the CRM note text is more templated / less natural.

## Future improvements

- Expand and continuously tune the keyword lists in `tools.py` based on
  real evaluation runs (this is already the intended workflow - see the
  "Known limitation" note in `outputs/evaluation_results.md`).
- Add a small local classifier (e.g. embeddings + nearest-neighbor) as a
  middle ground between pure keyword matching and a full LLM call, for
  cheaper/faster classification.
- Support multi-turn enquiries (a real conversation instead of a single
  message) so missing information can be asked for and filled in
  interactively.
- Add a lightweight web UI for the human-approval step instead of a
  terminal prompt.
