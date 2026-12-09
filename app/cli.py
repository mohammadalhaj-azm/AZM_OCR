"""Command-line entry point.

    uv run python -m app.cli extract <file> [--boxes]   # print extraction JSON (--boxes: line bboxes)
    uv run python -m app.cli analyze <file>     # extraction + ID detection (needs Ollama for the LLM step)
    uv run python -m app.cli download-models    # one-time OCR model download (needs internet)
    uv run python -m app.cli download-handwriting-model [--model ID]   # experimental handwriting model (~7.5 GB)
    uv run python -m app.cli download-printed-model [--model ID] [--revision SHA]   # printed Arabic model (~10 GB)
    uv run python -m app.cli audit-ref <externalId>   # the externalIdHash to search the audit trail for
    uv run python -m app.cli reseal             # re-encrypt stored data with RESULT_ENCRYPTION_KEY (key rotation)
"""

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    extract_p = sub.add_parser("extract", help="extract text from a file and print JSON")
    extract_p.add_argument("file", type=Path)
    extract_p.add_argument("--boxes", action="store_true", help="add lines with bounding boxes to OCR pages")
    analyze_p = sub.add_parser("analyze", help="extract text and detect identity documents; print JSON")
    analyze_p.add_argument("file", type=Path)
    analyze_p.add_argument("--boxes", action="store_true", help="add lines with bounding boxes to OCR pages")
    sub.add_parser("download-models", help="download the configured PaddleOCR models")
    hw_p = sub.add_parser("download-handwriting-model",
                          help="download the handwriting model (HANDWRITING_MODEL) into the Hugging Face cache")
    hw_p.add_argument("--model", help="Hugging Face model id (default: HANDWRITING_MODEL)")
    pr_p = sub.add_parser("download-printed-model",
                          help="download the printed Arabic model (PRINTED_AR_MODEL at PRINTED_AR_REVISION) into the "
                               "Hugging Face cache")
    pr_p.add_argument("--model", help="Hugging Face model id (default: PRINTED_AR_MODEL)")
    pr_p.add_argument("--revision", help="commit of the model repo (default: PRINTED_AR_REVISION)")
    ref_p = sub.add_parser("audit-ref", help="print the externalIdHash of a reference, to search the audit trail "
                                             "(uses RESULT_ENCRYPTION_KEY like the service)")
    ref_p.add_argument("external_id")
    sub.add_parser("reseal", help="re-encrypt what the PostgreSQL store holds with RESULT_ENCRYPTION_KEY (after a "
                                  "key rotation; old keys in RESULT_ENCRYPTION_OLD_KEYS)")
    args = parser.parse_args(argv)
    if args.command == "reseal":
        from app.api.store import make_store

        settings = get_settings()
        if settings.job_store != "postgres" or not settings.result_encryption_key:
            print("reseal needs JOB_STORE=postgres and RESULT_ENCRYPTION_KEY", file=sys.stderr)
            return 2
        store = make_store(settings)
        store.open()
        try:
            print(json.dumps(store.reseal_all()))
        finally:
            store.close()
        return 0

    if args.command == "audit-ref":
        from app.api.audit import ref_hasher

        print(ref_hasher(get_settings())(args.external_id))
        return 0

    if args.command == "download-handwriting-model":
        return download_handwriting_model(args.model or get_settings().handwriting_model)

    if args.command == "download-printed-model":
        s = get_settings()
        return download_printed_model(args.model or s.printed_ar_model, args.revision or s.printed_ar_revision or None)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic on Windows consoles

    from app.privacy import apply_offline_env

    if args.command != "download-models":
        apply_offline_env()

    from app.extractors import FileRejected, extract
    from app.ocr import make_ocr
    from app.ocr.engine import OcrEngine

    settings = get_settings()
    if args.command == "download-models":
        OcrEngine(settings, allow_download=True).load()
        print("OCR models ready")
        return 0

    try:
        if args.command == "analyze":
            from app.pipeline import Services, analyze

            out = analyze(args.file.read_bytes(), args.file.name, Services.create(settings), include_boxes=args.boxes)
        else:
            result = extract(args.file.read_bytes(), settings, make_ocr(settings))
            out = {"file": {"name": args.file.name, "mimeType": result.mime_type, "pages": len(result.pages)},
                   **result.to_json_dict(include_lines=args.boxes)}
    except FileRejected as e:
        print(json.dumps({"error": e.code, "message": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def download_handwriting_model(model: str) -> int:
    """One-time download (needs internet); the service itself loads it offline (local_files_only)."""
    if Path(model).is_dir():
        print(f"{model} is a local folder: nothing to download")
        return 0
    from huggingface_hub import snapshot_download

    # this command only: the service keeps HF_HUB_OFFLINE=1 (app/privacy.py)
    path = snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    print(f"handwriting model ready: {path}")
    return 0


def download_printed_model(model: str, revision: str | None) -> int:
    """One-time download (needs internet) into the Hugging Face cache, at the pinned revision: the vLLM server and the
    transformers backend both load it offline from there."""
    if Path(model).is_dir():
        print(f"{model} is a local folder: nothing to download")
        return 0
    from huggingface_hub import snapshot_download

    # weights, config, processor and tokenizer; not the example images
    path = snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    print(f"printed Arabic model ready: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
