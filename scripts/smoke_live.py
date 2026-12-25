"""End-to-end check of a RUNNING gateway using the official OpenAI Python SDK.

For each model it verifies: plain completion, streaming, a tool call (both
non-streaming and streaming), and the tool-result round trip. It then checks that
the chaos header still produces a successful answer for each real provider.

Usage (gateway running with TOMATO_EVAL_HOOKS=1):
    python -m scripts.smoke_live
    python -m scripts.smoke_live --url http://localhost:8000 --models mock/echo
Set TOMATO_API_KEY to reuse a key; otherwise a team is created via /api/eval/team.
Exit code is non-zero if any check fails. Nothing here prints API keys.
"""

import argparse
import json
import os
import sys

import httpx
from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
TOOL_PROMPT = [{"role": "user", "content": "What is the weather in Pune right now? tool:get_weather"}]

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def guarded(name: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # report, keep going
        check(name, False, f"{type(exc).__name__}: {str(exc)[:200]}")


def test_model(client: OpenAI, model: str) -> None:
    print(f"\n== {model}")

    def plain():
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Say hello in five words."}]
        )
        text = r.choices[0].message.content or ""
        check("non-streaming completion", bool(text.strip()), repr(text[:60]))
        check("usage reported", bool(r.usage and r.usage.total_tokens > 0))

    def streaming():
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Count from 1 to 5."}],
            stream=True,
            stream_options={"include_usage": True},
        )
        pieces, usage, finish = [], None, None
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:
                if choice.delta.content:
                    pieces.append(choice.delta.content)
                finish = choice.finish_reason or finish
        check("streaming completion", len(pieces) >= 1 and finish == "stop", f"{len(pieces)} chunks")
        check("streaming usage chunk", bool(usage and usage.total_tokens > 0))

    def tool_nonstream():
        r = client.chat.completions.create(model=model, messages=TOOL_PROMPT, tools=TOOLS)
        choice = r.choices[0]
        calls = choice.message.tool_calls or []
        ok = bool(calls) and calls[0].function.name == "get_weather" and choice.finish_reason == "tool_calls"
        check("tool call (non-streaming)", ok, f"finish_reason={choice.finish_reason}")
        if not calls:
            return
        args = json.loads(calls[0].function.arguments or "{}")
        check("tool arguments are valid JSON", isinstance(args, dict), str(args))
        follow_up = TOOL_PROMPT + [
            choice.message.model_dump(exclude_none=True),
            {"role": "tool", "tool_call_id": calls[0].id, "content": '{"temp_c": 24, "sky": "clear"}'},
        ]
        r2 = client.chat.completions.create(model=model, messages=follow_up, tools=TOOLS)
        check("tool result round trip", bool((r2.choices[0].message.content or "").strip()))

    def tool_stream():
        stream = client.chat.completions.create(model=model, messages=TOOL_PROMPT, tools=TOOLS, stream=True)
        acc: dict[int, dict] = {}
        finish = None
        for chunk in stream:
            for choice in chunk.choices:
                finish = choice.finish_reason or finish
                for tc in choice.delta.tool_calls or []:
                    slot = acc.setdefault(tc.index, {"name": "", "args": ""})
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["args"] += tc.function.arguments
        ok = bool(acc) and acc[0]["name"] == "get_weather" and finish == "tool_calls"
        valid = False
        try:
            valid = isinstance(json.loads(acc[0]["args"]), dict)
        except Exception:
            pass
        check("tool call (streaming)", ok and valid, f"finish_reason={finish} acc={acc}")

    for name, fn in [("plain", plain), ("streaming", streaming), ("tool", tool_nonstream), ("tool-stream", tool_stream)]:
        guarded(name, fn)


def test_chaos(client: OpenAI, providers: list[str]) -> None:
    print("\n== chaos header")
    for failing in providers:
        def one():
            raw = client.chat.completions.with_raw_response.create(
                model="auto",
                messages=[{"role": "user", "content": "Say OK."}],
                extra_headers={"X-Tomato-Chaos": f"fail-provider={failing}"},
            )
            served_by = raw.headers.get("x-tomato-provider")
            text = raw.parse().choices[0].message.content or ""
            check(f"chaos fail-provider={failing} still succeeds", bool(text.strip()) and served_by != failing,
                  f"served by {served_by}")
        guarded(f"chaos {failing}", one)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get("GATEWAY_URL", "http://localhost:8000"))
    parser.add_argument("--models", nargs="*", help="default: every model from /v1/models")
    args = parser.parse_args()

    key = os.environ.get("TOMATO_API_KEY")
    if not key:
        resp = httpx.post(f"{args.url}/api/eval/team", json={}, timeout=30)
        resp.raise_for_status()
        key = resp.json()["api_key"]
        print("Created a throwaway team via /api/eval/team")

    client = OpenAI(base_url=f"{args.url}/v1", api_key=key, timeout=60, max_retries=0)
    providers = httpx.get(f"{args.url}/api/eval/providers", timeout=30).json()["providers"]
    print("Providers:", providers)

    models = args.models or [m.id for m in client.models.list().data]
    for model in models:
        test_model(client, model)
    if not args.models:
        test_chaos(client, providers)

    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
