"""Small chat-completion wrapper shared by all agents.

Every agent talks to the model through the same callable interface:
``llm(system_prompt, user_prompt, json_output=False) -> str``. Keeping that
interface tiny lets the tests swap in a scripted fake model.
"""

import os
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI

PROVIDER_SETTINGS = {
    "groq": {
        "key_name": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model_name": "GROQ_MODEL_NAME",
        "default_model": "openai/gpt-oss-20b",
    },
    "xai": {
        "key_name": "XAI_API_KEY",
        "base_url": "https://api.x.ai/v1",
        "model_name": "GROK_MODEL_NAME",
        "default_model": "grok-4.7-latest",
    },
}

load_dotenv(Path(__file__).with_name(".env"))


class ChatLLM(Protocol):
    def __call__(self, system: str, user: str, *, json_output: bool = False) -> str: ...


class OpenAICompatibleLLM:
    """Calls any OpenAI-compatible chat-completions endpoint (Groq, xAI)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 4000,
        timeout: float = 180.0,
    ) -> None:
        # A step normally takes 30-90 s; the timeout stops a stuck request
        # from hanging the whole workflow (the SDK default is 10 minutes).
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=1
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def __call__(self, system: str, user: str, *, json_output: bool = False) -> str:
        extra = {"response_format": {"type": "json_object"}} if json_output else {}
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **extra,
        )
        if not response.choices:
            raise RuntimeError("The model returned no response choices.")
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError("The model returned an empty response.")
        return content


def llm_from_env() -> OpenAICompatibleLLM:
    """Build the client from LLM_PROVIDER and the matching key in .env."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    settings = PROVIDER_SETTINGS.get(provider)
    if settings is None:
        raise ValueError("LLM_PROVIDER must be 'groq' or 'xai'.")

    key = os.getenv(settings["key_name"], "").strip()
    if not key or key.startswith("your_"):
        raise RuntimeError(f"Set {settings['key_name']} in this folder's .env file.")
    model = os.getenv(settings["model_name"], settings["default_model"]).strip()
    if not model:
        raise RuntimeError(f"{settings['model_name']} cannot be empty.")
    return OpenAICompatibleLLM(key, settings["base_url"], model)
