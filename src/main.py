"""
main.py
-------
Command-line entry point for the Lead Qualification Agent.

Two modes:

  python src/main.py                     -> interactive mode, type an enquiry
  python src/main.py --sample 3           -> run sample lead #3 from data/sample_leads.json
  python src/main.py --all-samples        -> run every sample lead (no LLM, no approval prompt)
  python src/main.py --no-llm             -> force the rule-based pipeline only
  python src/main.py --auto-approve       -> skip the interactive approval prompt (used by eval)

This file also shows, in `demo_manual_tool_calls()`, how the tools in
tools.py were called manually (Day 2) before the full pipeline in
agent.py existed - kept here so the progression is visible in code, not
just in commit history.
"""

import argparse
import json
import sys

import agent
import tools
from utils import read_json
import config


def demo_manual_tool_calls():
    """Day 2: call each tool by hand, one at a time, on a single example."""
    enquiry = (
        "Hi, we run a real estate agency in Dubai. We are missing many buyer "
        "leads because our team responds late on WhatsApp and calls. We want "
        "an AI system that can reply quickly, qualify leads, and book "
        "appointments. We are looking to start within the next month."
    )

    print("\n--- Manual tool calls (Day 2 demo) ---")

    details = tools.extract_lead_details(enquiry)
    print("1. extract_lead_details ->", details)

    service_types = tools.classify_service_type(enquiry)
    print("2. classify_service_type ->", service_types)

    missing = tools.check_missing_information(details)
    print("3. check_missing_information ->", missing)

    score = tools.calculate_lead_score(enquiry, details, service_types)
    print("4. calculate_lead_score ->", score)

    next_action = tools.suggest_next_action(score["lead_score"], missing, service_types)
    print("5. suggest_next_action ->", next_action)

    crm_note = tools.create_mock_crm_note(details, service_types, missing, next_action)
    print("6. create_mock_crm_note ->", crm_note)

    approval = tools.human_approval_step({"crm_note": crm_note}, approve=False)
    print("7. human_approval_step (rejected on purpose for the demo) ->", approval)
    print("--- end demo ---\n")


def cli_decision_fn(output: dict) -> bool:
    """Ask a real human on the terminal whether to approve this CRM note."""
    print("\nProposed CRM note:")
    print(f"  {output.get('crm_note')}\n")
    answer = input("Approve and save this CRM note? [y/N]: ").strip().lower()
    return answer == "y"


def auto_approve_decision_fn(output: dict) -> bool:
    """Non-interactive approval used for batch/demo runs - always approves."""
    return True


def run_one(enquiry: str, use_llm: bool, decision_fn) -> dict:
    result = agent.process_lead(enquiry, use_llm=use_llm, decision_fn=decision_fn)
    print(json.dumps(result["output"], indent=2))
    if result["approval"]:
        print(f"\nApproval status: {result['approval']['status']}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Lead Qualification Agent")
    parser.add_argument("--sample", type=int, help="Run sample lead N (1-indexed) from data/sample_leads.json")
    parser.add_argument("--all-samples", action="store_true", help="Run every sample lead, no approval prompt")
    parser.add_argument("--no-llm", action="store_true", help="Force the rule-based pipeline (skip the LLM)")
    parser.add_argument("--auto-approve", action="store_true", help="Skip the interactive approval prompt")
    parser.add_argument("--demo", action="store_true", help="Run the Day 2 manual tool-call demo")
    args = parser.parse_args()

    if args.demo:
        demo_manual_tool_calls()
        return

    use_llm = not args.no_llm
    if use_llm and not config.has_api_key():
        key_env = config.api_key_env_for_model()
        print(
            f"Note: no {key_env} found for model '{config.MODEL_NAME}' - "
            "running the rule-based pipeline instead.\n"
        )
        use_llm = False

    decision_fn = auto_approve_decision_fn if args.auto_approve else cli_decision_fn

    if args.all_samples:
        samples = read_json(config.SAMPLE_LEADS_PATH, default=[])
        for i, lead in enumerate(samples, start=1):
            print(f"\n===== Sample lead {i}: {lead.get('label', '')} =====")
            run_one(lead["enquiry"], use_llm=use_llm, decision_fn=auto_approve_decision_fn)
        return

    if args.sample:
        samples = read_json(config.SAMPLE_LEADS_PATH, default=[])
        if not (1 <= args.sample <= len(samples)):
            print(f"--sample must be between 1 and {len(samples)}")
            sys.exit(1)
        enquiry = samples[args.sample - 1]["enquiry"]
        print(f"\nEnquiry:\n{enquiry}\n")
        run_one(enquiry, use_llm=use_llm, decision_fn=decision_fn)
        return

    print("Lead Qualification Agent - paste a lead enquiry (Ctrl+D / Ctrl+Z to submit):\n")
    enquiry = sys.stdin.read()
    run_one(enquiry, use_llm=use_llm, decision_fn=decision_fn)


if __name__ == "__main__":
    main()
