import json
from pathlib import Path
from datetime import datetime, timezone

def human_approval_step(crm_note: str, output_path: str = "outputs/approved_crm_notes.json") -> bool:
    print("\n" + "="*70 + "\nHUMAN APPROVAL REQUIRED\n" + "="*70)
    print("\nCRM NOTE:\n" + crm_note)
    print("="*70)
    approval = input("\nApprove this CRM note? [y/n]: ").strip().lower()
    if approval not in {"y","yes"}:
        print("\nRejected. CRM note was NOT saved.")
        return False
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if output_file.exists():
        try: existing = json.loads(output_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError: existing = []
    if not isinstance(existing, list): existing = [existing]
    existing.append({"approved_at":datetime.now(timezone.utc).isoformat(),"crm_note":crm_note})
    output_file.write_text(json.dumps(existing, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"\nApproved CRM note saved to: {output_file}")
    return True
