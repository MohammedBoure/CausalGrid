"""Gemini integration seam for AI-controlled Causal Grid players.

This file intentionally avoids a hard dependency on any Gemini SDK. The actual
transport can be added later while the game already exposes stable observations,
action schemas, and action application.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from urllib import error, request
from typing import Any, Mapping, Protocol

from ..agent_control import AgentControlPlane


class GeminiTransport(Protocol):
    """Minimal transport expected from a future Gemini client wrapper."""

    def generate_action(self, request: Mapping[str, Any]) -> Mapping[str, Any] | str:
        """Return a JSON action object or a string containing one JSON object."""


@dataclass(frozen=True)
class GeminiConfig:
    api_key_env: str = "GEMINI_API_KEY"
    model_env: str = "GEMINI_MODEL"
    default_model: str = "gemini-2.5-flash"
    api_key_value: str | None = None
    model_value: str | None = None
    max_controls: int = 80

    @property
    def api_key(self) -> str | None:
        return self.api_key_value or os.environ.get(self.api_key_env)

    @property
    def model(self) -> str:
        return self.model_value or os.environ.get(self.model_env, self.default_model)


class GeminiHttpTransport:
    """Small REST transport for the Gemini generateContent endpoint."""

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key is empty")
        self.api_key = api_key.strip()
        self.timeout = timeout

    def generate_action(self, request_payload: Mapping[str, Any]) -> Mapping[str, Any] | str:
        model = str(request_payload["model"])
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {
            "systemInstruction": {
                "parts": [{"text": str(request_payload["system"])}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(request_payload, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
            },
        }
        data = json.dumps(body).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Gemini connection failed: {exc}") from exc
        return self._extract_text(json.loads(raw))

    @staticmethod
    def _extract_text(response_payload: Mapping[str, Any]) -> str:
        candidates = response_payload.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini response did not include candidates")
        content = candidates[0].get("content", {})
        parts = content.get("parts", [])
        texts = [str(part.get("text", "")) for part in parts if part.get("text")]
        if not texts:
            raise RuntimeError("Gemini response did not include text")
        return "\n".join(texts)


class GeminiAgentAdapter:
    """Build Gemini-ready prompts and apply the model's JSON action."""

    def __init__(
        self,
        control_plane: AgentControlPlane,
        player_id: str,
        config: GeminiConfig | None = None,
        transport: GeminiTransport | None = None,
        goal: str = "",
    ) -> None:
        self.control_plane = control_plane
        self.player_id = player_id
        self.config = config or GeminiConfig()
        self.transport = transport
        self.goal = goal

    def build_request(self) -> dict[str, Any]:
        observation = self.control_plane.observe(self.player_id, max_controls=self.config.max_controls)
        goal_text = self.goal.strip() or "Study the world, protect stable entities, and make cautious progress."
        return {
            "model": self.config.model,
            "system": f"{self.control_plane.prompt_contract()} Goal: {goal_text}",
            "agent_goal": goal_text,
            "action_schema": self.control_plane.action_schema(),
            "observation": observation,
            "output_contract": (
                "Return exactly one compact JSON object. Do not include prose. Keep rationale and "
                "expected_effect under 25 words each."
            ),
        }

    def parse_action(self, model_output: Mapping[str, Any] | str) -> dict[str, Any]:
        if isinstance(model_output, Mapping):
            return dict(model_output)
        text = model_output.strip()
        if text.startswith("```"):
            text = self._strip_code_fence(text)
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("Gemini output did not contain a JSON object")
        return dict(json.loads(text[start : end + 1]))

    def apply_action(self, action: Mapping[str, Any] | str) -> dict[str, Any]:
        parsed = self.parse_action(action) if isinstance(action, str) else dict(action)
        return self.control_plane.act(self.player_id, parsed)

    def decide_and_apply(self) -> dict[str, Any]:
        if self.transport is None:
            raise RuntimeError(
                "No Gemini transport configured. Add an SDK/HTTP wrapper that implements "
                "GeminiTransport.generate_action(request)."
            )
        request = self.build_request()
        output = self.transport.generate_action(request)
        return self.apply_action(output)

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
