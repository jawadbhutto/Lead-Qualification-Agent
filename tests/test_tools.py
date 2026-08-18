"""
tests/test_tools.py
--------------------
Basic tests for the tools in src/tools.py, covering:
  - classification
  - missing information detection
  - lead scoring
  - next-action recommendation

Run with:  python -m pytest tests/ -v
(from the project root; src/ is added to the path via conftest logic
below so the tests can `import tools` directly, matching how main.py
and agent.py import it.)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import tools  # noqa: E402
from agent import run_rule_based_pipeline, validate_enquiry  # noqa: E402


REAL_ESTATE_ENQUIRY = (
    "Hi, we run a real estate agency in Dubai. We are missing many buyer "
    "leads because our team responds late on WhatsApp and calls. We want "
    "an AI system that can reply quickly, qualify leads, and book "
    "appointments. We are looking to start within the next month."
)


# ---------------------------------------------------------------------
# classify_service_type
# ---------------------------------------------------------------------

def test_classify_service_type_whatsapp_and_crm():
    result = tools.classify_service_type(REAL_ESTATE_ENQUIRY)
    assert "WhatsApp Automation" in result
    assert "CRM Automation" in result


def test_classify_service_type_unknown_for_irrelevant_text():
    result = tools.classify_service_type("hey do u guys sell laptops")
    assert result == ["Unknown / Other"]


def test_classify_service_type_voice_agent():
    result = tools.classify_service_type(
        "We need a voice agent that can answer phone calls for our clinic."
    )
    assert "AI Voice Agent" in result


# ---------------------------------------------------------------------
# check_missing_information
# ---------------------------------------------------------------------

def test_check_missing_information_flags_budget_and_name():
    details = tools.extract_lead_details(REAL_ESTATE_ENQUIRY)
    missing = tools.check_missing_information(details)
    assert "Budget range" in missing
    assert "Lead name" in missing
    assert "Company name" in missing


def test_check_missing_information_not_flagged_when_present():
    details = {
        "lead_name": "Ahmed", "company": "Acme Co", "industry": "Home Services",
        "location": "Karachi", "requirement": "we currently use HubSpot, 50 leads per month, team of 5, i am the founder",
        "timeline": "Within next month", "budget": "$500",
    }
    missing = tools.check_missing_information(details)
    assert "Budget range" not in missing
    assert "Lead name" not in missing
    assert "Timeline / urgency" not in missing


# ---------------------------------------------------------------------
# calculate_lead_score
# ---------------------------------------------------------------------

def test_calculate_lead_score_good_fit_for_rich_enquiry():
    details = tools.extract_lead_details(REAL_ESTATE_ENQUIRY)
    service_types = tools.classify_service_type(REAL_ESTATE_ENQUIRY)
    result = tools.calculate_lead_score(REAL_ESTATE_ENQUIRY, details, service_types)
    assert 0 <= result["lead_score"] <= 100
    assert result["lead_quality"] in ("Low Fit", "Medium Fit", "Good Fit")
    # This enquiry has a clear problem, industry, requirement, timeline and
    # a tool mention (WhatsApp) but no budget - expect a solidly high score.
    assert result["lead_score"] >= 70
    assert result["lead_quality"] == "Good Fit"


def test_calculate_lead_score_low_fit_for_vague_enquiry():
    enquiry = "Hi, can you help us with AI stuff for our business? Not sure what we need yet."
    details = tools.extract_lead_details(enquiry)
    service_types = tools.classify_service_type(enquiry)
    result = tools.calculate_lead_score(enquiry, details, service_types)
    assert result["lead_quality"] == "Low Fit"


def test_calculate_lead_score_never_exceeds_bounds():
    enquiry = ("We are missing leads, struggling, overwhelmed, our budget is $10,000, "
               "we need this within the next month, we use whatsapp and crm and hubspot, "
               "real estate agency, workflow automation.")
    details = tools.extract_lead_details(enquiry)
    service_types = tools.classify_service_type(enquiry)
    result = tools.calculate_lead_score(enquiry, details, service_types)
    assert 0 <= result["lead_score"] <= 100


# ---------------------------------------------------------------------
# suggest_next_action
# ---------------------------------------------------------------------

def test_suggest_next_action_reject_for_low_score():
    action = tools.suggest_next_action(20, ["Budget range", "Lead name"], ["Unknown / Other"])
    assert action == "Request technical requirements"


def test_suggest_next_action_reject_for_low_score_known_service():
    action = tools.suggest_next_action(20, ["Budget range"], ["WhatsApp Automation"])
    assert action == "Reject / deprioritize"


def test_suggest_next_action_good_fit_with_gaps_asks_discovery():
    action = tools.suggest_next_action(
        78, ["Lead name", "Company name", "Budget range", "Current CRM or communication tools", "Expected lead volume"],
        ["WhatsApp Automation", "CRM Automation"],
    )
    assert action == "Ask discovery questions and schedule a consultation call"


def test_suggest_next_action_good_fit_few_gaps_sends_proposal():
    action = tools.suggest_next_action(85, ["Company name"], ["Custom Software"])
    assert action == "Send basic proposal"


# ---------------------------------------------------------------------
# human_approval_step
# ---------------------------------------------------------------------

def test_human_approval_step_rejects_without_saving(tmp_path, monkeypatch):
    import config
    fake_path = tmp_path / "approved_crm_notes.json"
    monkeypatch.setattr(config, "APPROVED_CRM_NOTES_PATH", fake_path)
    monkeypatch.setattr(tools, "APPROVED_CRM_NOTES_PATH", fake_path)

    result = tools.human_approval_step({"crm_note": "test note"}, approve=False)
    assert result["saved"] is False
    assert not fake_path.exists()


def test_human_approval_step_saves_when_approved(tmp_path, monkeypatch):
    import config
    fake_path = tmp_path / "approved_crm_notes.json"
    monkeypatch.setattr(config, "APPROVED_CRM_NOTES_PATH", fake_path)
    monkeypatch.setattr(tools, "APPROVED_CRM_NOTES_PATH", fake_path)

    result = tools.human_approval_step({"crm_note": "test note"}, approve=True)
    assert result["saved"] is True
    assert fake_path.exists()


# ---------------------------------------------------------------------
# error handling / validation
# ---------------------------------------------------------------------

def test_validate_enquiry_empty():
    assert validate_enquiry("") == "empty_input"
    assert validate_enquiry(None) == "empty_input"
    assert validate_enquiry("   ") == "empty_input"


def test_validate_enquiry_too_short():
    assert validate_enquiry("need help") == "too_short"


def test_validate_enquiry_irrelevant():
    assert validate_enquiry("12345 !!!! ????? ,,,,,") == "irrelevant_input"


def test_validate_enquiry_ok_for_real_enquiry():
    assert validate_enquiry(REAL_ESTATE_ENQUIRY) is None


def test_rule_based_pipeline_always_has_required_keys():
    from utils import REQUIRED_OUTPUT_KEYS
    for enquiry in ["", "hi", REAL_ESTATE_ENQUIRY, "12345 !!!!"]:
        output = run_rule_based_pipeline(enquiry)
        for key in REQUIRED_OUTPUT_KEYS:
            assert key in output


def test_rule_based_pipeline_matches_expected_example_shape():
    output = run_rule_based_pipeline(REAL_ESTATE_ENQUIRY)
    assert output["industry"] == "Real Estate"
    assert output["lead_name"] is None
    assert output["company"] is None
    assert output["lead_quality"] == "Good Fit"
    assert isinstance(output["missing_information"], list)
    assert "WhatsApp Automation" in output["service_needed"]
