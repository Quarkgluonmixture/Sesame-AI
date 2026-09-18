#!/usr/bin/env python3
"""Sequential probe for success rate and latency SLO checks.

Example:
  python3 scripts/perf_probe.py --host http://127.0.0.1:8000 --requests 30
"""

import argparse
import json
import statistics
import urllib.request


def post_json(url: str, payload: dict, timeout: int = 300) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return response.status, data
    except Exception:
        return 0, {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--session-prefix", default="perf-session")
    parser.add_argument("--max-audio-length-ms", type=int, default=10000)
    parser.add_argument("--timeout-s", type=int, default=300)
    args = parser.parse_args()

    ok = 0
    ttfb_values: list[int] = []
    total_values: list[int] = []

    for index in range(1, args.requests + 1):
        session_id = f"{args.session_prefix}-{index // 5}"
        payload = {
            "session_id": session_id,
            "user_text": f"Please give me one calm productivity tip #{index}.",
            "style": "maya_public_demo",
            "max_audio_length_ms": args.max_audio_length_ms,
        }
        status, data = post_json(f"{args.host}/v1/maya/speak", payload, timeout=args.timeout_s)
        if status != 200:
            print(f"request={index} status={status} fail")
            continue

        metrics = data.get("metrics", {})
        ttfb = int(metrics.get("ttfb_ms", 0))
        total = int(metrics.get("total_ms", 0))
        ttfb_values.append(ttfb)
        total_values.append(total)
        ok += 1
        print(f"request={index} status=200 ttfb_ms={ttfb} total_ms={total}")

    success_rate = (ok / args.requests) * 100 if args.requests else 0.0
    print("\n=== Summary ===")
    print(f"success_rate={success_rate:.2f}% ({ok}/{args.requests})")
    if ttfb_values:
        print(f"ttfb_avg_ms={statistics.mean(ttfb_values):.1f} ttfb_p95_ms={statistics.quantiles(ttfb_values, n=20)[18]:.1f}")
    if total_values:
        print(f"total_avg_ms={statistics.mean(total_values):.1f} total_p95_ms={statistics.quantiles(total_values, n=20)[18]:.1f}")

    # Target gates from plan
    ttfb_gate = all(v < 8000 for v in ttfb_values) if ttfb_values else False
    total_gate = all(v < 25000 for v in total_values) if total_values else False
    success_gate = success_rate >= 95.0
    print(f"gate_ttfb_under_8s={ttfb_gate}")
    print(f"gate_total_under_25s={total_gate}")
    print(f"gate_success_rate_ge_95={success_gate}")

    return 0 if (ttfb_gate and total_gate and success_gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
