"""Check the LLM gateway (/v1/llm) from outside, and whether the model behind it can drive an agent tool such as ARTEX.

    LLM_GATEWAY_KEY=... python scripts/check_llm_gateway.py https://<ocr-host>/v1/llm

Standard library only. Makes 4 small calls: the model and its context length, a plain reply, a streamed reply, and a
streamed tool call. An agent can't work without the last one: vLLM must have been started with
`--enable-auto-tool-choice --tool-call-parser <parser for this model>`. The key is read from the environment and
never printed. Exit code 0 = everything an agent needs works.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

TOOL = {"type": "function", "function": {
    "name": "http_get", "description": "Fetch a URL and return the status code and body.",
    "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}}


def call(url: str, key: str, body: dict | None = None):
    """(status, reply, seconds to the first event). The reply is JSON, or the list of events of a stream."""
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0, first, events = time.perf_counter(), None, []
    try:
        with urllib.request.urlopen(req, timeout=330) as r:
            if not (body or {}).get("stream"):
                return r.status, json.loads(r.read()), None
            for line in r:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    first = first or time.perf_counter() - t0
                    events.append(json.loads(line[5:]))
            return r.status, events, first
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)["error"], None
        except (ValueError, KeyError, TypeError):
            return e.code, {"message": f"not a reply of the OCR service: {raw[:120]!r}"}, None
    except (OSError, ValueError) as e:
        return 0, {"message": f"{type(e).__name__}: {e}"}, None


def deltas(events) -> list[dict]:
    return [choice.get("delta") or {} for e in events for choice in e.get("choices") or []]


def main() -> int:
    key = os.environ.get("LLM_GATEWAY_KEY", "")
    if len(sys.argv) != 2 or not key:
        print(__doc__)
        return 2
    base, failed = sys.argv[1].rstrip("/"), []

    def report(name: str, ok: bool, detail: str) -> None:
        print(f"[{'ok' if ok else 'FAILED'}] {name}: {detail}")
        if not ok:
            failed.append(name)

    status, reply, _ = call(f"{base}/models", key)
    models = reply.get("data") or []
    if status != 200 or not models:
        report("model", False, f"HTTP {status} {reply.get('message', 'the LLM server does not serve the text model')}")
        return 1
    model, window = models[0]["id"], models[0].get("max_model_len")
    report("model", True, f"{model}, context length {window or 'not reported'}")

    ask = {"model": model, "max_tokens": 200, "temperature": 0}
    hello = [{"role": "user", "content": "Reply with the word ready."}]
    status, reply, _ = call(f"{base}/chat/completions", key, {**ask, "messages": hello})
    report("chat", status == 200 and bool(reply.get("choices")), f"HTTP {status} {reply.get('message', '')}")

    status, reply, first = call(f"{base}/chat/completions", key, {**ask, "messages": hello, "stream": True})
    ok = status == 200 and any(d.get("content") for d in deltas(reply))
    report("streaming", ok, f"first event after {first:.1f} s" if ok else f"HTTP {status} {reply}")

    fetch = [{"role": "user", "content": "Use the tool to fetch http://example.test/health"}]
    status, reply, _ = call(f"{base}/chat/completions", key,
                            {**ask, "messages": fetch, "tools": [TOOL], "stream": True})
    parts = [t.get("function") or {} for d in deltas(reply) for t in d.get("tool_calls") or []] if status == 200 else []
    try:
        arguments = json.loads("".join(p.get("arguments") or "" for p in parts))
    except ValueError:
        arguments = None
    ok = any(p.get("name") == "http_get" for p in parts) and isinstance(arguments, dict) and "url" in arguments
    why = "the model answered without calling the tool" if status == 200 else f"HTTP {status} {reply.get('message')}"
    report("tool calling", ok, "the model called the tool with valid arguments" if ok else why)

    if not failed and window:
        print(f"\nIn ARTEX set the profile's context window to about {int(window * 0.92 / 1000)} (thousand tokens).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
