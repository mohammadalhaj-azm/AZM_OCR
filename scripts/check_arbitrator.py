"""Send every PDF / image in a folder to POST /v1/arbitrator/eligibility and print one line per file.

    python scripts/check_arbitrator.py "<folder>" --url https://<server> --name "<person>"   # key from OCR_API_KEY
    python scripts/check_arbitrator.py "<folder>" --url http://127.0.0.1:8000 --name "<person>" --expect relevant

For checking real (redacted) samples against a running server with the real models. The samples stay where they
are: nothing is copied or stored. Every file is checked for the same person (--name, required by the endpoint).
Prints file name, HTTP status, decision, nameFound, isArbitrator, confidence and reasonEn; never the key, the name
or the evidence quotes. Exit code 1 when --expect is given and a file got a different status. Standard library
only.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

TYPES = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp"}


def post(url: str, key: str, path: Path, name: str, timeout: float) -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n{name}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"document{path.suffix}\"\r\n"
            f"Content-Type: {TYPES[path.suffix.lower()]}\r\n\r\n").encode() + path.read_bytes() + \
        f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/arbitrator/eligibility", data=body, method="POST", headers={
        "X-Api-Key": key, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--url", required=True, help="the service, e.g. https://ocr.example.internal")
    ap.add_argument("--name", required=True, help="the person to check (must be an arbitrator or tribunal member)")
    ap.add_argument("--key-env", default="OCR_API_KEY", help="environment variable holding the API key")
    ap.add_argument("--expect", choices=["relevant", "not_relevant", "insufficient_information"])
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()
    key = os.environ.get(args.key_env, "")
    if not key:
        print(f"set {args.key_env} to an API key with the arbitrator.eligibility permission", file=sys.stderr)
        return 2
    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in TYPES)
    if not files:
        print("no PDF or image files in the folder", file=sys.stderr)
        return 2
    wrong = 0
    for path in files:
        code, body = post(args.url, key, path, args.name, args.timeout)
        if code != 200:
            print(f"{path.name}: HTTP {code} {body.get('error', {}).get('code', '')}")
            wrong += bool(args.expect)
            continue
        status = body.get("status")
        print(f"{path.name}: {status}  nameFound={body.get('nameFound')}  isArbitrator={body.get('isArbitrator')}  "
              f"confidence={body.get('confidence')} ({body.get('confidenceLevel')})  "
              f"verified={sum(e['verified'] for e in body.get('evidence', []))}/{len(body.get('evidence', []))}  "
              f"warnings={','.join(body.get('warnings', [])) or '-'}\n    {body.get('reasonEn', '')}")
        wrong += bool(args.expect and status != args.expect)
    if args.expect:
        print(f"\n{len(files) - wrong} of {len(files)} as expected ({args.expect})")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
