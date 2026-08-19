import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import validate_enquiry
from tools import LeadDetails, ServiceClassification, _calculate_lead_score, human_approval_step


def test_validate_enquiry():
    assert validate_enquiry("") == "empty_input"
    assert validate_enquiry("Hi") == "too_short"
    assert validate_enquiry("Can you build WhatsApp automation for our sales team within 30 days?") is None


def test_pydantic_service_schema():
    result = ServiceClassification(services=["WhatsApp Automation", "Invalid", "WhatsApp Automation"])
    assert result.services == ["WhatsApp Automation"]


def test_score_is_deterministic_python():
    details = LeadDetails(
        company="Example Realty",
        industry="Real Estate",
        requirement="Automate buyer lead follow-up",
        timeline="Within one month",
        budget="$5,000",
    ).model_dump()
    result = _calculate_lead_score(
        "We need CRM and WhatsApp integration.",
        details,
        ["WhatsApp Automation", "CRM Automation"],
        [],
    )
    assert result["lead_score"] == 100
    assert result["lead_quality"] == "Good Fit"


def test_human_approval_reject(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "APPROVED_CRM_NOTES_PATH", tmp_path / "approved.json")
    result = human_approval_step({"crm_note": "test"}, approve=False)
    assert result["saved"] is False
    assert not (tmp_path / "approved.json").exists()
