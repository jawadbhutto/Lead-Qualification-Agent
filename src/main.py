"""CLI entry point."""
import argparse
import json

from agent import run_agent
from tools import human_approval_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Lead Qualification Agent")
    parser.add_argument("enquiry", nargs="?", help="Raw lead enquiry")
    args = parser.parse_args()

    enquiry = args.enquiry or input("Lead enquiry: ").strip()
    result = run_agent(enquiry)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    approve = input("Approve CRM note? [y/N]: ").strip().lower() == "y"
    print(human_approval_step(result, approve=approve))


if __name__ == "__main__":
    main()
