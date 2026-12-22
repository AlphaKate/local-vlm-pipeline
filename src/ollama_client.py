"""Local-only HTTP client for Ollama (enforces localhost privacy and offline operation)."""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from config import ALLOWED_LOCAL_HOSTS, DEFAULT_TIMEOUT_SEC, OLLAMA_BASE_URL

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


class LocalPrivacyError(ValueError):
    """Raised when a non-local Ollama URL is supplied."""


def validate_local_url(base_url: str) -> str:
    """Ensure the Ollama endpoint is strictly local (no cloud uploads)."""
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in ALLOWED_LOCAL_HOSTS:
        raise LocalPrivacyError(
            f"Refusing non-local endpoint '{base_url}'. "
            f"Only local hosts {sorted(ALLOWED_LOCAL_HOSTS)} are permitted."
        )
    return base_url.rstrip("/")


def encode_image_base64(image_path: Path) -> str:
    """Read a local image file and return base64 string for Ollama."""
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def strip_thinking_and_extract_json(raw_text: str) -> str:
    """Remove optional <think> tags or markdown code fences to isolate JSON."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1].strip()
    return cleaned


def _compact_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip verbose descriptions/titles to keep local VLM prompt token counts small and fast."""
    drop_keys = {"title", "description", "additionalProperties"}
    if isinstance(schema, dict):
        return {
            k: _compact_schema(v)
            for k, v in schema.items()
            if k not in drop_keys
        }
    if isinstance(schema, list):
        return [_compact_schema(item) for item in schema]
    return schema


class LocalOllamaClient:
    """Minimal, dependency-free local Ollama client using stdlib urllib."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        timeout_sec: int = DEFAULT_TIMEOUT_SEC,
        think: bool = False,
    ) -> None:
        self.base_url = validate_local_url(base_url)
        self.timeout_sec = timeout_sec
        self.think = think
        # Explicitly disable proxies so localhost requests work offline and under corporate/sandbox proxies
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code} at {url}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local Ollama at {self.base_url}. "
                f"Make sure Ollama is running locally. Details: {exc}"
            ) from exc

    def list_models(self) -> list[str]:
        data = self._request_json("GET", "/api/tags")
        return [m["name"] for m in data.get("models", []) if "name" in m]

    def ensure_model_available(self, model: str) -> None:
        models = self.list_models()
        if model in models:
            return
        # Handle implicit :latest tag
        if ":" not in model and f"{model}:latest" in models:
            return
        raise RuntimeError(
            f"Model '{model}' is not installed locally in Ollama. "
            f"Installed models: {models}. Run: ollama pull {model}"
        )

    def chat_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        image_paths: list[Path] | None = None,
        temperature: float = 0.1,
        num_predict: int = 2048,
        max_retries: int = 2,
    ) -> tuple[T, float]:
        """Call Ollama /api/chat with fast JSON mode + strict Pydantic validation."""
        images_b64 = [encode_image_base64(p) for p in (image_paths or [])]
        schema_json = json.dumps(
            _compact_schema(response_model.model_json_schema()),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        full_system = (
            f"{system_prompt.strip()}\n\n"
            "Return a single valid JSON object matching this JSON Schema "
            "(no markdown fences, no commentary, NEVER copy field names or schema descriptions as values — use [] if a list has no items):\n"
            f"{schema_json}"
        )

        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if images_b64:
            user_msg["images"] = images_b64

        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": full_system},
            user_msg,
        ]
        messages = list(base_messages)

        last_error: Exception | None = None
        start = time.perf_counter()

        for attempt in range(max_retries + 1):
            # Scale token budget on retries in case a reasoning model exhausted thinking tokens
            token_budget = num_predict * (attempt + 1)
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": temperature,
                    "num_predict": token_budget,
                    "num_ctx": 8192,
                },
            }
            if self.think:
                payload["think"] = True
            raw_resp = self._request_json("POST", "/api/chat", payload)
            msg = raw_resp.get("message", {})
            content = (msg.get("content") or "").strip()
            candidate_json = strip_thinking_and_extract_json(content)

            try:
                parsed = response_model.model_validate_json(candidate_json)
                return parsed, round(time.perf_counter() - start, 2)
            except ValidationError as exc:
                last_error = exc
                print(
                    f"[ollama] Attempt {attempt + 1}/{max_retries + 1} validation failed ({str(exc).splitlines()[0]})",
                    flush=True,
                )
                if attempt < max_retries:
                    if not content:
                        # Empty content usually means thinking exhausted num_predict; retry cleanly with larger budget
                        messages = list(base_messages)
                    else:
                        messages.append({"role": "assistant", "content": content})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Your previous response did not match the required JSON schema. "
                                    f"Validation error: {exc}. "
                                    "Return ONLY a valid JSON object matching the exact schema."
                                ),
                            }
                        )

        raise RuntimeError(
            f"Failed to parse valid structured JSON from model '{model}' after {max_retries + 1} attempts: {last_error}"
        )
