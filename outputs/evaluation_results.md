# Evaluation Results - Lead Qualification Agent

This file records the results of testing the agent against the 15 sample
leads in `data/sample_leads.json`, run through the rule-based pipeline
(`agent.run_rule_based_pipeline`, i.e. `python src/main.py --all-samples --no-llm`).

The same evaluation approach applies when `ANTHROPIC_API_KEY` is set and
`run_agent()` is used instead - the LLM path is expected to match or
improve on these results for extraction and CRM-note quality, while
`lead_score` stays identical either way because scoring never touches
the LLM.

Hallucination is judged specifically on whether any field contains
information that was **not** present in, or reasonably implied by, the
original enquiry text.

| # | Lead Input (label) | Correct Service Type? | Missing Info Detected? | Lead Score Reasonable? | CRM Note Accurate? | Hallucination? | Notes |
|---|---|---|---|---|---|---|---|
| 1 | real_estate | Yes | Yes | Yes (85, Good Fit) | Yes | No | Matches the example in the plan almost exactly; correctly flags no budget mentioned. |
| 2 | home_services | Yes (AI Voice Agent) | Yes | Yes (70, Good Fit) | Yes | No | Budget ("$500 per month") and name ("Ahmed Raza") both extracted correctly. |
| 3 | saas_product | Yes (RAG Chatbot) | Yes | Yes (60, Medium Fit) | Yes | No | Correctly notes no timeline or budget given; "Intercom" mention correctly avoided "Current CRM" flag. |
| 4 | ecommerce | Yes (WhatsApp + Workflow Automation) | Yes | Yes (70, Good Fit) | Yes | No | Budget correctly left null ("need to check with my partner" is not a number). |
| 5 | healthcare | **No** | Yes | Partially (40, Medium Fit is arguably low for a clear problem) | Partially | No | Keyword list has no match for "reminders / reschedule" language, so it fell back to "Unknown / Other" instead of Workflow Automation. Known limitation - see below. |
| 6 | vague_missing_info | Yes (Unknown / Other is correct here) | Yes | Yes (0, Low Fit) | Yes | No | Deliberately vague lead; agent correctly refuses to guess an industry or service. |
| 7 | no_budget | Yes (Workflow Automation) | Yes | Yes (60, Medium Fit) | Yes | No | Correctly leaves budget null even though the lead explicitly says "no defined budget". |
| 8 | urgent_timeline | Yes (WhatsApp + Workflow Automation) | Yes | Yes (100, Good Fit) | Yes | No | Urgency correctly captured as "ASAP / Urgent"; budget "$3000" extracted correctly. |
| 9 | multiple_requirement | Yes (4 categories) | Yes | Yes (80, Good Fit) | Yes | No | Handles a multi-service enquiry correctly; budget regex fix confirmed ("$8,000", not a false match on "investors,"). |
| 10 | poor_fit | Yes (Unknown / Other) | Yes | Yes (0, Low Fit) | Yes | No | "Do u guys sell laptops" is out of scope - correctly scored 0 and flagged for deprioritization. |
| 11 | poor_fit_2 | Yes (Unknown / Other) | Yes | Yes (0, Low Fit) | Yes | No | Gibberish input handled gracefully, no crash, no fabricated fields. |
| 12 | education | Yes (WhatsApp Automation) | Yes | Yes (100, Good Fit) | Yes | No | Budget ("$200") and urgency both captured correctly despite a small, tight budget. |
| 13 | legal_firm | Yes (Workflow Automation) | Yes | Yes (40, Medium Fit) | Yes | No | Correctly leaves timeline null ("not sure about timeline yet"). |
| 14 | custom_software | Yes (Custom Software) | Yes | Yes (50, Medium Fit) | Yes | No | Company name ("TechNova Group") and budget ("$15,000") extracted correctly after regex fix; "Manufacturing" industry keyword added during testing so this now classifies correctly too. |
| 15 | short_input | N/A (rejected before classification) | N/A | N/A (0, Low Fit, by design) | Yes | No | Correctly caught by the "too short" input-validation check (Day 4 error handling) instead of being sent through the pipeline. |

## Summary

- **15/15** leads produced a final JSON object with every required key (see `utils.REQUIRED_OUTPUT_KEYS`).
- **14/15** leads got a correct service-type classification.
- **0/15** leads showed hallucinated fields - every null stayed null when the source text didn't state it.
- **1 known limitation** found and documented (see below) rather than silently ignored.

## Known limitation found during evaluation

`classify_service_type()` and `check_missing_information()` rely on keyword
matching, so phrasing that doesn't use one of the listed keywords can be
missed (lead #5: "send reminders and reschedule patients automatically"
didn't match any keyword, even though it's clearly workflow automation).
This is a predictable trade-off of keeping the scoring/classification
logic in plain Python rather than the LLM: it's 100% deterministic and
explainable, but it needs its keyword lists maintained over time. The
`Manufacturing` industry keyword (lead #14) was added directly as a
result of running this evaluation, which is the intended workflow: use
the eval results to improve `tools.py`, then re-run the eval.

## Error handling verified

| Scenario | Behavior |
|---|---|
| Empty input (`""`, `None`, whitespace) | `validate_enquiry()` returns `"empty_input"`; a safe default JSON is returned, no exception. |
| Very short input (`"need help"`) | Returns `"too_short"`; same safe-default behavior. |
| Irrelevant input (`"12345 !!!! ????? ,,,,,"`) | Returns `"irrelevant_input"`; same safe-default behavior. |
| Missing `ANTHROPIC_API_KEY` | `run_agent()` logs a notice and transparently falls back to `run_rule_based_pipeline()`. |
| LLM API failure (network/auth/rate-limit) | Caught in a broad `except Exception` around the API call in `run_agent()`; falls back to the rule-based pipeline. |
| Invalid JSON from the LLM | `_parse_json_response()` tries strict parsing, then strips markdown fences, then extracts the first `{...}` block; if all fail, falls back to the rule-based pipeline. |
| Tool failure inside the pipeline | Each tool call in `run_rule_based_pipeline()` and `_dispatch_tool()` is individually wrapped in `try/except`, so one broken tool degrades that field instead of crashing the whole request. |
| Final output missing a key | `ensure_required_keys()` runs on every output path (rule-based, LLM, and error paths) and fills in any missing key with a safe default. |
