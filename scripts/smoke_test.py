#!/usr/bin/env python3
"""Simple smoke test for orchestrator API.

Usage:
  python3 scripts/smoke_test.py --host http://127.0.0.1:8000 --session smoke-1
"""

import argparse
import base64
import json
import sys
import urllib.request


def post_json(url: str, payload: dict) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            data = json.loads(response.read().decode("utf-8"))
            return response.status, data
    except Exception as exc:  # noqa: BLE001
        print(f"request_failed url={url} err={exc}")
        return 0, {}


def get_json(url: str) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
            return response.status, data
    except Exception as exc:  # noqa: BLE001
        print(f"request_failed url={url} err={exc}")
        return 0, {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--session", default="smoke-session")
    args = parser.parse_args()

    status, ready = get_json(f"{args.host}/readyz")
    print(f"readyz status={status} body={ready}")
    if status != 200:
        return 1

    prompts = [
        "Hi Maya, can you help me plan my afternoon?",
        "I only have 90 minutes and feel a little overwhelmed.",
        "Give me a calmer version with fewer tasks.",
        "Now add one short motivating line.",
        "Thanks, summarize in three bullets.",
    ]

    for index, text in enumerate(prompts, start=1):
        payload = {
            "session_id": args.session,
            "user_text": text,
            "style": "maya_public_demo",
            "max_audio_length_ms": 10000,
        }
        status, data = post_json(f"{args.host}/v1/maya/speak", payload)
        print(f"turn={index} status={status}")
        if status != 200:
            print(data)
            return 1

        audio_b64 = data.get("audio_wav_base64", "")
        if not audio_b64:
            print("missing audio_wav_base64")
            return 1

        try:
            raw = base64.b64decode(audio_b64)
        except Exception as exc:  # noqa: BLE001
            print(f"invalid base64 audio: {exc}")
            return 1

        if len(raw) < 1024:
            print("audio too small, likely invalid")
            return 1

        metrics = data.get("metrics", {})
        print(
            f"  assistant_chars={len(data.get('assistant_text', ''))} "
            f"ttfb_ms={metrics.get('ttfb_ms')} total_ms={metrics.get('total_ms')}"
        )

    status, data = post_json(f"{args.host}/v1/maya/reset", {"session_id": args.session})
    print(f"reset status={status} body={data}")
    return 0 if status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
