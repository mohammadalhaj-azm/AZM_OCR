"""Check the models hosted in the Azm network from where the service will run (inside that network).

    python3 scripts/smoke_hosted.py                    # a generated test image
    python3 scripts/smoke_hosted.py --image page.png   # a page of yours (PNG): Nuqta and the layout service read it
    python3 scripts/smoke_hosted.py --env-file deploy/hosted.env

Standard library only (runs with the host's python3 or in the app container). Reads the URLs, model names and keys from
.env (same names as the service: LLM_*, PRINTED_AR_*, OCR_REMOTE_URL). For every server: reachable, the model ids it
serves (with max_model_len when the server reports it), and one real call with the request shape the service uses.
Prints status, ids, token counts and timings only: never keys, never the text a model read.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def read_env(path: Path | None = None) -> dict[str, str]:
    """--env-file, else .env, else deploy/hosted.env (the committed deployment configuration)."""
    out = {}
    env = path or next((p for p in (ROOT / ".env", ROOT / "deploy" / "hosted.env") if p.exists()), ROOT / ".env")
    print(f"settings from {env}")
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def test_png(width: int = 640, height: int = 200) -> bytes:
    """White image with three dark bars (text-like shapes), as PNG."""
    rows = []
    for y in range(height):
        row = bytearray(b"\xff" * width * 3)
        if any(top <= y < top + 18 for top in (40, 90, 140)):
            for x in range(60, width - 60):
                if (x // 14) % 3:  # gaps between "words"
                    row[x * 3:x * 3 + 3] = b"\x20\x20\x20"
        rows.append(b"\x00" + bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def request(url: str, key: str = "", body: dict | None = None, files: bytes | None = None, timeout: float = 120):
    """(status, json or None, seconds). Never raises for HTTP / network errors."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    elif files is not None:
        boundary = uuid.uuid4().hex
        data = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"image.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + files + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"    unreachable: {type(e).__name__}: {getattr(e, 'reason', e)}")
        return None, None, time.perf_counter() - t0
    secs = time.perf_counter() - t0
    try:
        return status, json.loads(raw), secs
    except ValueError:
        return status, None, secs


def models(base: str, key: str) -> set[str]:
    status, data, _ = request(base.rstrip("/") + "/models", key, timeout=10)
    if status != 200 or not data:
        print(f"    GET /models -> {status}" + (" (wrong key?)" if status in (401, 403) else ""))
        return set()
    ids = set()
    for m in data.get("data", []):
        ids.add(m.get("id"))
        print(f"    serves: {m.get('id')}  max_model_len={m.get('max_model_len', 'not reported')}")
    return ids


def report_chat(status, data, secs) -> None:
    if status != 200 or not data:
        print(f"    chat -> HTTP {status}: {json.dumps(data)[:300] if data else ''}")
        return
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    thinking = bool(msg.get("reasoning_content") or msg.get("reasoning")) or content.lstrip().startswith("<think>")
    usage = data.get("usage") or {}
    print(f"    chat -> 200 in {secs:.1f}s | finish={choice.get('finish_reason')} | prompt_tokens="
          f"{usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} | "
          f"reply chars={len(content)} | reasoning in reply: {thinking}")


def check_text(env: dict) -> None:
    base, key, model = env.get("LLM_BASE_URL", ""), env.get("LLM_API_KEY", ""), env.get("LLM_TEXT_MODEL", "")
    print(f"\n[text LLM] {base}")
    ids = models(base, key)
    if not ids:
        return
    if model not in ids:
        print(f"    LLM_TEXT_MODEL={model!r} is NOT served: set it to one of the ids above")
        model = sorted(ids)[0]
    extra = json.loads(env["LLM_EXTRA_BODY"]) if env.get("LLM_EXTRA_BODY") else {}
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
              "additionalProperties": False}
    body = {"model": model, "messages": [{"role": "user", "content": 'Answer {"ok": true}'}], "temperature": 0,
            "seed": 42, "max_tokens": 200,
            "response_format": {"type": "json_schema", "json_schema": {"name": "smoke", "schema": schema,
                                                                        "strict": True}}, **extra}
    print(f"    request as the service sends it (json_schema, extra body {extra or 'none'}):")
    report_chat(*request(base.rstrip("/") + "/chat/completions", key, body))


def check_vision(env: dict, png: bytes) -> None:
    base = env.get("LLM_VISION_BASE_URL") or env.get("LLM_BASE_URL", "")
    key = env.get("LLM_VISION_API_KEY") or env.get("LLM_API_KEY", "")
    model = env.get("LLM_VISION_MODEL", "")
    print(f"\n[vision LLM] {base}")
    ids = models(base, key)
    if not ids:
        return
    if model not in ids:
        print(f"    LLM_VISION_MODEL={model!r} is NOT served")
        return
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
    body = {"model": model, "messages": [{"role": "user", "content": [image, {"type": "text", "text": "Describe."}]}],
            "temperature": 0, "max_tokens": 50}
    report_chat(*request(base.rstrip("/") + "/chat/completions", key, body))


def check_nuqta(env: dict, png: bytes) -> None:
    base, key = env.get("PRINTED_AR_BASE_URL", ""), env.get("PRINTED_AR_API_KEY", "")
    model = env.get("PRINTED_AR_SERVED_NAME", "")
    print(f"\n[Nuqta] {base}")
    ids = models(base, key)
    if not ids:
        return
    if model not in ids:
        print(f"    PRINTED_AR_SERVED_NAME={model!r} is NOT served")
        return
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
    prompt = ("Transcribe the Arabic text in this image exactly as written. Include only the diacritics (tashkeel) "
              "that are visible in the image.")
    body = {"model": model, "messages": [{"role": "user", "content": [image, {"type": "text", "text": prompt}]}],
            "temperature": 0, "top_p": 1, "top_k": 1, "max_tokens": int(env.get("PRINTED_AR_MAX_NEW_TOKENS") or 3000),
            **THINK_OFF}
    report_chat(*request(base.rstrip("/") + "/chat/completions", key, body))


def check_layout(env: dict, png: bytes) -> None:
    base = env.get("OCR_REMOTE_URL", "").rstrip("/")
    print(f"\n[layout / PaddleOCR] {base}")
    if not base:
        print("    OCR_REMOTE_URL is empty")
        return
    status, _, secs = request(base + "/health", timeout=10)
    print(f"    GET /health -> {status} ({secs:.1f}s)")
    status, data, secs = request(base + "/analyze", files=png)
    if status != 200 or not data:
        print(f"    POST /analyze -> {status}")
        return
    lines = [ln for r in data.get("regions", []) for ln in r.get("lines") or []]
    print(f"    POST /analyze -> 200 in {secs:.1f}s | regions={len(data.get('regions', []))} lines={len(lines)} "
          f"| timings_ms={data.get('timings_ms')}")
    status, data, secs = request(base + "/recognize", files=png)
    print(f"    POST /recognize (whole image) -> {status} in {secs:.1f}s | keys={sorted(data) if data else None}"
          f" | score={data.get('score') if data else None}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, help="a PNG page to send instead of the generated test image")
    parser.add_argument("--env-file", type=Path, help="settings file (default: .env, else deploy/hosted.env)")
    args = parser.parse_args()
    env = read_env(args.env_file)
    png = args.image.read_bytes() if args.image else test_png()
    check_text(env)
    check_vision(env, png)
    check_nuqta(env, png)
    check_layout(env, png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
