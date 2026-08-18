"""
model_client.py
----------------
Provider-agnostic LLM client, built on LiteLLM (https://docs.litellm.ai).

The whole point of this file: swapping models should be a config change,
never a code change. LiteLLM normalizes ~100 providers behind one
OpenAI-shaped `completion()` call and one message/tool-call schema, so
`agent.py` never has to know whether it's talking to Groq, OpenAI,
Anthropic, Together, Fireworks, or a local Ollama model.

To switch models you only ever touch ONE of:
  - the MODEL_NAME env var / .env file, or
  - the model name field in the Streamlit sidebar (ModelSettings)

Naming convention is "<provider>/<model>":
    groq/openai/gpt-oss-120b        <- current default (Groq)
    groq/llama-3.3-70b-versatile
    openai/gpt-4o-mini
    anthropic/claude-sonnet-5
    together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo

Each provider needs its own API key present as an environment variable
(GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, ...) - see config.py's
PROVIDER_API_KEY_ENV map. LiteLLM reads these automatically; nothing in
this file ever touches a raw key.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import litellm
from litellm import completion

import config
from schemas import ModelSettings

logger = logging.getLogger("lead_agent.model_client")

# Don't crash on provider-specific kwargs the target model doesn't support
# (e.g. some providers reject `tool_choice` or certain sampling params).
litellm.drop_params = True
litellm.suppress_debug_info = True


class ModelCallError(Exception):
    """Raised when the LLM call fails after all configured retries."""


def default_settings() -> ModelSettings:
    """Build a ModelSettings object from config.py's env-driven defaults."""
    return ModelSettings(
        model_name=config.MODEL_NAME,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        max_retries=config.LLM_MAX_RETRIES,
        max_tool_turns=config.MAX_TOOL_TURNS,
    )


def call_model(
    messages: List[Dict[str, Any]],
    system: Optional[str] = None,
    tools: Optional[List[Dict]] = None,
    settings: Optional[ModelSettings] = None,
    stream: bool = False,
):
    """
    Thin, provider-agnostic wrapper around litellm.completion().

    Returns the raw LiteLLM ModelResponse (OpenAI-schema compatible:
    response.choices[0].message.content / .tool_calls / finish_reason).

    Raises ModelCallError if every retry attempt fails - callers should
    catch this and fall back to the rule-based pipeline rather than
    letting it bubble up to the user.
    """
    settings = settings or default_settings()

    full_messages: List[Dict[str, Any]] = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    kwargs: Dict[str, Any] = dict(
        model=settings.model_name,
        messages=full_messages,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
        stream=stream,
    )
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    last_exc: Optional[Exception] = None
    for attempt in range(settings.max_retries + 1):
        try:
            return completion(**kwargs)
        except Exception as exc:  # noqa: BLE001 - genuinely want to catch everything here
            last_exc = exc
            logger.warning(
                "Model call to '%s' failed (attempt %s/%s): %s",
                settings.model_name, attempt + 1, settings.max_retries + 1, exc,
            )

    raise ModelCallError(
        f"All {settings.max_retries + 1} attempt(s) to call '{settings.model_name}' failed: {last_exc}"
    )


def extract_text(response) -> str:
    """Pull the assistant's plain-text content out of a LiteLLM response."""
    try:
        return response.choices[0].message.content or ""
    except (AttributeError, IndexError):
        return ""


def extract_tool_calls(response) -> List[Dict[str, Any]]:
    """
    Normalize a LiteLLM response's tool calls into plain dicts:
        [{"id": ..., "name": ..., "arguments": {...}}]
    Returns [] if the model didn't call any tools.
    """
    try:
        raw_calls = response.choices[0].message.tool_calls or []
    except (AttributeError, IndexError):
        return []

    calls = []
    for tc in raw_calls:
        try:
            args = json.loads(tc.function.arguments) if tc.function.arguments else {}
        except (json.JSONDecodeError, TypeError):
            args = {}
        calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
    return calls


def assistant_message_with_tool_calls(response) -> Dict[str, Any]:
    """Build the OpenAI-shaped assistant message to append back into history."""
    message = response.choices[0].message
    entry: Dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ]
    return entry


def tool_result_message(tool_call_id: str, result: Any) -> Dict[str, Any]:
    """Build the OpenAI-shaped tool-result message for a given tool_call_id."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(result, default=str),
    }


def check_connectivity(settings: Optional[ModelSettings] = None) -> Dict[str, Any]:
    """
    Tiny, cheap call used by the Streamlit sidebar to verify a model +
    API key actually work before running a full pipeline. Never raises.
    """
    settings = settings or default_settings()
    try:
        response = call_model(
            messages=[{"role": "user", "content": "Reply with exactly: ok"}],
            settings=ModelSettings(**{**settings.model_dump(), "max_tokens": 8, "max_retries": 0}),
        )
        text = extract_text(response).strip()
        return {"ok": True, "model": settings.model_name, "sample_reply": text}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "model": settings.model_name, "error": str(exc)}
