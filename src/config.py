"""Application configuration."""
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
SAMPLE_LEADS_PATH = DATA_DIR / "sample_leads.json"
APPROVED_CRM_NOTES_PATH = OUTPUTS_DIR / "approved_crm_notes.json"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
MAX_TOOL_TURNS = int(os.getenv("MAX_TOOL_TURNS", "8"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
MIN_ENQUIRY_LENGTH = int(os.getenv("MIN_ENQUIRY_LENGTH", "12"))

SERVICES = [
    "AI Voice Agent",
    "WhatsApp Automation",
    "RAG Chatbot",
    "CRM Automation",
    "Workflow Automation",
    "Dashboard / Reporting",
    "Custom Software",
    "Unknown / Other",
]

QUALITY_LABELS = ["Low Fit", "Medium Fit", "Good Fit"]
NEXT_ACTIONS = [
    "Ask for missing details",
    "Schedule discovery call",
    "Send basic proposal",
    "Send portfolio/examples",
    "Reject/deprioritize",
    "Request technical requirements",
]
