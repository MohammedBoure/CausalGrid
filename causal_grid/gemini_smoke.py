"""Independent Gemini API connectivity check for local AI definitions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib import error, parse, request

from .ai.gemini_adapter import GeminiHttpTransport


AI_DEFINITIONS_FILE = "ai_players.local.json"


def _config_path() -> Path:
    configured = os.environ.get("CAUSAL_GRID_AI_FILE", "").strip()
    return Path(configured) if configured else Path.cwd() / AI_DEFINITIONS_FILE


def _first_gemini_ai(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    definitions = payload.get("ais", payload) if isinstance(payload, dict) else payload
    if not isinstance(definitions, list):
        raise ValueError("AI file must contain an 'ais' list or a raw list")
    for entry in definitions:
        if isinstance(entry, dict) and str(entry.get("provider", "")).lower() == "gemini":
            return entry
    raise ValueError("No Gemini AI definition found")


def _list_models(api_key: str) -> list[str]:
    encoded_key = parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={encoded_key}"
    with request.urlopen(url, timeout=25.0) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [
        model["name"].split("/", 1)[1]
        for model in payload.get("models", [])
        if "generateContent" in model.get("supportedGenerationMethods", [])
    ]


def _request_payload(model: str) -> dict[str, object]:
    return {
        "model": model,
        "system": "Return exactly one JSON object. No prose.",
        "agent_goal": "Connectivity test",
        "action_schema": {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {"type": "string"},
                "control_id": {"type": "string"},
                "rationale": {"type": "string"},
            },
        },
        "observation": {
            "player": {"player_id": "test", "tick": 0},
            "controls": [
                {
                    "id": "player:test",
                    "type": "player",
                    "label": "Player",
                    "actions": ["probe"],
                }
            ],
            "allowed_actions": ["probe"],
        },
        "output_contract": 'Return {"kind":"probe","control_id":"player:test","rationale":"ok"}.',
    }


def _generate(api_key: str, model: str) -> tuple[bool, str]:
    try:
        output = GeminiHttpTransport(api_key, timeout=25.0).generate_action(_request_payload(model))
        return True, str(output)[:500]
    except error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:900]}"
    except Exception as exc:
        return False, str(exc)[:900]


def _generate_raw_query(api_key: str, model: str) -> tuple[bool, str]:
    encoded_key = parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={encoded_key}"
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": 'Return only this JSON: {"kind":"probe","control_id":"player:test","rationale":"ok"}'
                    }
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=25.0) as response:
            return True, response.read().decode("utf-8")[:500]
    except error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:900]}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"[:900]


def main() -> None:
    path = _config_path()
    ai = _first_gemini_ai(path)
    api_key = str(ai.get("api_key", "")).strip()
    model = str(ai.get("model", "gemini-2.5-flash")).strip()
    if not api_key:
        raise SystemExit("Gemini API key is empty in the AI file")

    print(f"AI file: {path.name}")
    print(f"Configured model: {model}")
    try:
        models = _list_models(api_key)
        print(f"models endpoint: ok ({len(models)} generateContent models)")
    except Exception as exc:
        print(f"models endpoint: failed ({type(exc).__name__}: {exc})")
        return

    candidates: list[str] = []
    for candidate in (
        model,
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
    ):
        if candidate in models and candidate not in candidates:
            candidates.append(candidate)

    for candidate in candidates:
        header_ok, header_message = _generate(api_key, candidate)
        query_ok, query_message = _generate_raw_query(api_key, candidate)
        print(f"{candidate}: header {'ok' if header_ok else 'failed'}")
        print(header_message)
        print(f"{candidate}: query {'ok' if query_ok else 'failed'}")
        print(query_message)
        if header_ok or query_ok:
            return


if __name__ == "__main__":
    main()
