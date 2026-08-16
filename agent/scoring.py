from .schemas import LeadDetails, LeadScore

def calculate_lead_score(details: LeadDetails, service_categories: list[str]) -> LeadScore:
    breakdown = {"clear_business_problem":0,"relevant_industry_or_use_case":0,"clear_requirement":0,"timeline_mentioned":0,"budget_mentioned":0,"tools_or_integrations_mentioned":0}
    if details.requirement and len(details.requirement.strip()) >= 20: breakdown["clear_business_problem"] = 20
    if details.industry or any(s != "Unknown / Other" for s in service_categories): breakdown["relevant_industry_or_use_case"] = 20
    if details.requirement and len(details.requirement.strip()) >= 10: breakdown["clear_requirement"] = 20
    if details.timeline: breakdown["timeline_mentioned"] = 15
    if details.budget: breakdown["budget_mentioned"] = 15
    if details.tools_or_integrations: breakdown["tools_or_integrations_mentioned"] = 10
    score = min(100, sum(breakdown.values()))
    quality = "Low Fit" if score <= 39 else "Medium Fit" if score <= 69 else "Good Fit"
    return LeadScore(score=score, quality=quality, breakdown=breakdown)
