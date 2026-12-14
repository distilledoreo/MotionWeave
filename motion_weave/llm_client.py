"""Lightweight stdlib-only LLM client for Text-to-Pose (OpenAI-compatible / Ollama / Gemini / Anthropic)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .anatomical_pose import POSE_SYSTEM_PROMPT, extract_json_object

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "OPENAI_COMPAT": {
        "label": "OpenAI / OpenRouter / Local Ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
    },
    "GEMINI": {
        "label": "Google Gemini API",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-pro",
    },
    "ANTHROPIC": {
        "label": "Anthropic Claude API",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-4-5",
    },
}


def build_user_prompt(prompt_text: str, current_pose: dict[str, Any] | None = None) -> str:
    """Format the user message for generating a fresh pose or refining an existing one."""
    cleaned = prompt_text.strip()
    if current_pose is not None:
        return (
            f"Current pose JSON:\n{json.dumps(current_pose, indent=2)}\n\n"
            f"Requested refinement: {cleaned}\n"
            "Return ONLY the complete updated pose JSON object."
        )
    return (
        f"Generate a 3D character pose matching this description: {cleaned}\n"
        "Return ONLY the valid pose JSON object."
    )


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach LLM endpoint ({url}): {exc.reason}") from exc


def request_pose_from_llm(
    prompt_text: str,
    provider: str = "OPENAI_COMPAT",
    base_url: str = "",
    model: str = "",
    api_key: str = "",
    current_pose: dict[str, Any] | None = None,
    temperature: float = 0.2,
    timeout: int = 90,
) -> tuple[dict[str, Any], str]:
    """Call the configured LLM endpoint and parse the returned anatomical pose JSON.

    Returns:
        (parsed_pose_dict, raw_response_text)
    """
    if not prompt_text or not prompt_text.strip():
        raise ValueError("Enter a pose description prompt first.")

    defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["OPENAI_COMPAT"])
    url_base = (base_url.strip() or defaults["base_url"]).rstrip("/")
    model_name = model.strip() or defaults["model"]
    user_msg = build_user_prompt(prompt_text, current_pose=current_pose)

    if provider == "GEMINI":
        if not api_key.strip():
            raise ValueError("Gemini API key is required in Add-on Preferences.")
        url = f"{url_base}/models/{model_name}:generateContent?key={api_key.strip()}"
        payload = {
            "system_instruction": {"parts": [{"text": POSE_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "responseMimeType": "application/json",
            },
        }
        resp = _post_json(url, payload, {"Content-Type": "application/json"}, timeout=timeout)
        candidates = resp.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {resp}")
        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = "".join(str(part.get("text", "")) for part in parts)

    elif provider == "ANTHROPIC":
        if not api_key.strip():
            raise ValueError("Anthropic API key is required in Add-on Preferences.")
        url = f"{url_base}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key.strip(),
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": model_name,
            "max_tokens": 1024,
            "temperature": float(temperature),
            "system": POSE_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_msg}],
        }
        resp = _post_json(url, payload, headers, timeout=timeout)
        blocks = resp.get("content") or []
        raw_text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")

    else:
        # OpenAI-compatible (Ollama, LM Studio, llama.cpp, OpenAI, OpenRouter, DeepSeek, etc.)
        url = url_base if url_base.endswith("/chat/completions") else f"{url_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        payload = {
            "model": model_name,
            "temperature": float(temperature),
            "messages": [
                {"role": "system", "content": POSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        resp = _post_json(url, payload, headers, timeout=timeout)
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM returned no choices: {resp}")
        raw_text = str(choices[0].get("message", {}).get("content", ""))

    parsed = extract_json_object(raw_text)
    return parsed, raw_text
