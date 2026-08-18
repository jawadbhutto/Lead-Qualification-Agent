# Workflow

## What "tool calling" means here

A normal chatbot just turns text into text - it reasons and replies, but
it can't reliably do things like arithmetic, look things up, or save a
file, because all it has is language. **Tool calling** (also called
function calling) means giving the model a list of real functions it's
allowed to invoke, each with a name, a description, and a schema for its
inputs. When the model decides a function would help answer the current
request, instead of guessing an answer it returns a structured request
to call that function with specific arguments. The application runs the
real Python function, sends the result back to the model, and the model
continues reasoning with that real data in hand. This is what turns a
chatbot into an **agent**: something that can decide when to use a tool,
not just talk about the topic.

In this project, `src/agent.py` gives Claude five tools (extraction,
classification, missing-information detection, scoring, and next-action
suggestion) built from the plain-Python functions in `src/tools.py`. The
model decides which to call and in what order for a given enquiry; the
actual computation always happens in Python, never inside the model.

## End-to-end pipeline

```
Lead enquiry received
        |
        v
Details extracted            extract_lead_details()
        |
        v
Service classified           classify_service_type()
        |
        v
Missing information checked  check_missing_information()
        |
        v
Lead score calculated        calculate_lead_score()   <-- never uses the LLM
        |
        v
Next action suggested        suggest_next_action()
        |
        v
CRM note generated           create_mock_crm_note()
        |
        v
Human approval requested     human_approval_step()
        |
        v
Approved note saved locally  outputs/approved_crm_notes.json
```

Every enquiry goes through the same eight stages, whether it's handled by
`run_rule_based_pipeline()` (pure Python) or `run_agent()` (Claude
tool-calling, Day 3). Both paths converge on the same JSON shape and both
end with the human-approval gate before anything is written to disk.

## Why not every step should be handled by the LLM

Some steps genuinely need language understanding - reading a free-form
enquiry, deciding what a vague phrase like "something to help our team
respond faster" is really asking for, or writing a natural-sounding CRM
note. Those use the LLM.

Other steps need to be **predictable, auditable, and cheap**:

- **Lead scoring** uses fixed point values (see the table in the README)
  so the same enquiry always produces the same score, and anyone can
  check *why* a lead scored 78 instead of 60 by reading the code - no
  model non-determinism, no prompt-sensitivity, no need to spend tokens
  on arithmetic a `for` loop already does perfectly.
- **Saving files** (approved CRM notes) is a plain file-write. There's no
  reasoning involved, and an LLM shouldn't be in the loop for something
  that touches disk without a clear, reviewable trigger.
- **Approval** is a human decision by definition - the whole point of
  `human_approval_step()` is that a person, not the model, has the final
  say before anything is treated as "real". Only after `approve=True`
  is a CRM note appended to `outputs/approved_crm_notes.json`; a rejected
  note is discarded.
- **Validation** (empty input, missing keys, invalid JSON) has to run
  *before or around* the LLM call, precisely because it exists to catch
  cases where the LLM path failed or wasn't trustworthy.

Keeping these steps in plain Python also means the whole pipeline still
works with **zero API calls** - useful for testing, for demos without an
API key, and as a safety net whenever the LLM path fails for any reason
(see the error-handling table in `outputs/evaluation_results.md`).

## Human approval flow

1. The pipeline produces a structured JSON output and a `crm_note`.
2. `human_approval_step()` is called with that output and an
   approve/reject decision.
   - In the CLI (`src/main.py`), the decision comes from a real
     `input()` prompt shown to the person running the tool.
   - In batch/demo runs (`--all-samples`, `--auto-approve`, and the
     evaluation script), the decision comes from a function that always
     approves, so 15+ leads can be tested without 15+ manual prompts.
3. If approved, the full structured output is appended to
   `outputs/approved_crm_notes.json`.
4. If rejected, nothing is written - the note is simply discarded, and
   the function returns `{"status": "rejected", "saved": false}` so the
   caller knows nothing was persisted.
