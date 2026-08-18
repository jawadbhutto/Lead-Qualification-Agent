"""
config.py
---------
Central place for configuration and environment variables.

Nothing in this file talks to the LLM or does business logic - it just
loads settings so the rest of the app doesn't scatter os.getenv() calls
everywhere.

Model selection is provider-agnostic (see model_client.py): MODEL_NAME
uses LiteLLM's "<provider>/<model>" convention, so switching from Groq
to OpenAI, Anthropic, or anything else LiteLLM supports is a one-line
env var change - no code changes anywhere in the project.
"""

import os
from pathlib import Path

# Load a .env file if python-dotenv is installed and a .env file exists.
# This is optional - the app still works with real environment variables
# set some other way (export, Docker, CI secrets, etc).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv is not installed - that's fine, we just skip it.
    pass


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

SAMPLE_LEADS_PATH = DATA_DIR / "sample_leads.json"
APPROVED_CRM_NOTES_PATH = OUTPUTS_DIR / "approved_crm_notes.json"
EVALUATION_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.md"


# ---------------------------------------------------------------------
# LLM / model settings (provider-agnostic, powered by LiteLLM)
# ---------------------------------------------------------------------

# "<provider>/<model>" - change this (or set MODEL_NAME in .env / the
# Streamlit sidebar) to point the whole app at a different model.
# Default matches the current setup: openai/gpt-oss-120b served by Groq.
MODEL_NAME = os.getenv("MODEL_NAME", "groq/openai/gpt-oss-120b")

# Sampling / call settings - small, structured JSON outputs, so these
# defaults are intentionally modest.
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
MAX_TOOL_TURNS = int(os.getenv("MAX_TOOL_TURNS", "6"))

# Which environment variable holds the API key for each LiteLLM provider
# prefix. Add a line here if you switch to a provider not yet listed -
# everything else (model_client.py, has_api_key(), the Streamlit
# sidebar) picks it up automatically.
PROVIDER_API_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "fireworks_ai": "FIREWORKS_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "xai": "XAI_API_KEY",
    "ollama": None,  # local - no key needed
}


def provider_for_model(model_name: str = None) -> str:
    """'groq/openai/gpt-oss-120b' -> 'groq'. Falls back to 'openai' if no prefix."""
    model_name = model_name or MODEL_NAME
    return model_name.split("/")[0].lower() if "/" in model_name else "openai"


def api_key_env_for_model(model_name: str = None) -> str:
    provider = provider_for_model(model_name)
    return PROVIDER_API_KEY_ENV.get(provider, "OPENAI_API_KEY")


def has_api_key(model_name: str = None) -> bool:
    """True if an API key is configured for whichever provider MODEL_NAME points to."""
    key_env = api_key_env_for_model(model_name)
    if key_env is None:  # e.g. a local provider like ollama
        return True
    return bool(os.getenv(key_env, "").strip())


# ---------------------------------------------------------------------
# Lead scoring configuration (Section 6 of the plan)
# ---------------------------------------------------------------------
SCORE_WEIGHTS = {
    "clear_business_problem": 20,
    "relevant_industry_or_use_case": 20,
    "clear_requirement": 20,
    "timeline_mentioned": 15,
    "budget_mentioned": 15,
    "tools_or_integrations_mentioned": 10,
}

SCORE_RANGES = [
    (0, 39, "Low Fit"),
    (40, 69, "Medium Fit"),
    (70, 100, "Good Fit"),
]

# Minimum characters an enquiry needs before we treat it as a "real"
# lead rather than a very-short / low-signal input (Day 4 error handling).
MIN_ENQUIRY_LENGTH = 15
