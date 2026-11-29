"""First check of printed extract-and-answer on a server: is Nuqta reachable, and what does one document give?

    python3 scripts/smoke_printed.py contract.pdf -q "ما هو مبلغ الإيجار؟" -q "What is the contract number?"
    python3 scripts/smoke_printed.py page.png --lang ar --full       # --full: print the whole result JSON

Standard library only (runs with the host's python3). Reads API_KEYS from .env (the first key) unless --key is given;
talks to the app at --url (default http://127.0.0.1:8000). Prints counts, timings, agreement and the answers; the page
text only with --full (it is document content: don't paste it anywhere you wouldn't paste the document).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def env_key() -> str | None:
    env = ROOT / ".env"
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("API_KEYS="):
            return line.split("=", 1)[1].split(",")[0].strip() or None
    return None


def call(url: str, key: str, data: bytes | None = None, content_type: str | None = None) -> dict:
    req = urllib.request.Request(url, data=data, headers={"X-Api-Key": key})
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{url}: HTTP {e.code} {e.read().decode(errors='replace')[:500]}")


def multipart(file: Path, fields: list[tuple[str, str]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n".encode() + file.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("file", type=Path)
    p.add_argument("-q", "--question", action="append", default=[])
    p.add_argument("--lang", choices=["auto", "ar", "en"], default="auto")
    p.add_argument("--correct", action="store_true", help="also let the text LLM correct the text")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--key", help="API key (default: the first of API_KEYS in .env)")
    p.add_argument("--full", action="store_true", help="print the whole result JSON (contains the document text)")
    args = p.parse_args()
    key = args.key or env_key()
    if not key:
        sys.exit("no API key: pass --key or run from the repo folder with a .env")

    health = call(f"{args.url}/health/printed", key)
    print("health/printed:", json.dumps(health))
    if not health.get("enabled") or health.get("reachable") is False or health.get("modelServed") is False:
        print("WARNING: Nuqta is not usable: Arabic pages will fall back to PaddleOCR (flagged), or fail")

    fields = [("lang", args.lang), ("correct", str(args.correct).lower())] + [("questions", q) for q in args.question]
    body, ctype = multipart(args.file, fields)
    t0 = time.time()
    job = call(f"{args.url}/v1/printed/extract-and-answer", key, body, ctype)
    job_id = job["jobId"]
    while job.get("status") not in ("done", "failed"):
        time.sleep(1)
        job = call(f"{args.url}/v1/jobs/{job_id}?wait=20", key)
    print(f"job {job_id}: {job['status']} in {time.time() - t0:.1f} s")
    if job["status"] == "failed":
        print("error:", json.dumps(job.get("error")))
        return 1
    if args.full:
        print(json.dumps(job, ensure_ascii=False, indent=2))
        return 0
    for page in job["pages"]:
        r = page.get("route") or {}
        print(f"page {page['page']}: language={r.get('language')} engine={page.get('engine')} "
              f"warnings={page.get('warnings') or []} agreement={json.dumps(page.get('agreement'))} "
              f"signals={json.dumps(r.get('signals'))}")
    print("review items:", dict(Counter(it["category"] for it in job.get("review", []))))
    print("timings ms:", json.dumps(job.get("timingsMs")))
    print("processing:", json.dumps(job.get("processing"), ensure_ascii=False))
    for a in job.get("answers", []):
        print(f"Q: {a['question']}\n  {a['status']}: {a['answer']} (needsReview={a['needsReview']}, "
              f"citations verified={[c['verified'] for c in a['citations']]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
