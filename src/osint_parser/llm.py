"""Minimal local Ollama client with schema-constrained JSON output."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from osint_parser.config import CONFIG


class LLMUnavailable(RuntimeError):
    """The Ollama server cannot be reached (retrying or splitting the request will not help)."""


class LocalLLM:
    def __init__(self, settings: Any | None = None) -> None:
        self.settings = settings or CONFIG.llm

    @property
    def _url(self) -> str:
        host = self.settings.host.rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        return host + "/api/chat"

    @staticmethod
    def _parse(text: str) -> dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                raise
            value = json.loads(text[start:end + 1])
        if not isinstance(value, dict):
            raise ValueError("Model did not return a JSON object.")
        return value

    def chat_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        retries: int = 2,
    ) -> dict[str, Any]:
        s = self.settings
        payload = {
            "model": s.model,
            "stream": False,
            "format": schema,
            "keep_alive": "10m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": s.temperature,
                "seed": 0,
                "num_ctx": s.num_ctx,
                "num_predict": s.max_new_tokens,
            },
        }

        last_error: Exception | None = None
        for attempt in range(retries + 1):
            # Identical settings give identical output, so vary them on retry.
            payload["options"]["temperature"] = s.temperature if attempt == 0 else 0.3
            payload["options"]["seed"] = attempt
            body = json.dumps(payload).encode("utf-8")
            try:
                request = urllib.request.Request(
                    self._url, data=body, headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(request, timeout=s.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                if data.get("done_reason") == "length":
                    raise RuntimeError("Model output was truncated (hit max_new_tokens).")
                return self._parse(data["message"]["content"])
            except urllib.error.URLError as exc:
                raise LLMUnavailable(
                    f"Cannot reach Ollama at {self._url}. Is `ollama serve` running "
                    f"and is model '{s.model}' pulled? ({exc})"
                ) from exc
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                last_error = exc

        raise RuntimeError(f"Model returned invalid JSON after retries: {last_error}")