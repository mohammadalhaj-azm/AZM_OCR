"""Write a production .env for the Docker deployment, from .env.example with freshly generated secrets.

    python3 scripts/make_env.py                # GPU server, NVIDIA L4 24 GB (default): + printed Arabic on vLLM
    python3 scripts/make_env.py --gpu t4       # GPU server, Tesla T4 16 GB: float16, smaller vLLM share
    python3 scripts/make_env.py --gpu t4 --printed-backend transformers   # T4 plan B: Nuqta inside the app
    python3 scripts/make_env.py --cpu          # CPU only: docker-compose.yml, printed Arabic model off
    python3 scripts/make_env.py --hosted       # models hosted in the Azm network (no GPU here): fill in the keys after

The handwriting model is off in every preset for now (printed documents first): HANDWRITING_ENABLED=false.

Standard library only (runs with the host's python3, no uv needed). Refuses to overwrite an existing .env unless
--force is given (new secrets would lock you out of the stored results: RESULT_ENCRYPTION_KEY and the Postgres
password must stay the same once the database exists). The generated API key is printed once; keep it.
"""

import argparse
import base64
import os
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# Printed Arabic model (Nuqta) per GPU. vLLM shares are ESTIMATES (weights ~9.5 GB): check nvidia-smi and the
# "KV cache" line of `docker compose logs vllm-printed` on the first start (docker-compose.printed.yml).
GPU_PRESETS = {
    "l4": {"PRINTED_AR_DTYPE": "bfloat16", "VLLM_PRINTED_DTYPE": "bfloat16", "VLLM_PRINTED_GPU_MEM": "0.55",
           "VLLM_PRINTED_MAX_SEQS": "8", "VLLM_PRINTED_EXTRA": "", "PRINTED_AR_CONCURRENCY": "8"},
    # Turing: no bf16. Eager mode saves the CUDA-graph memory; fewer pages at once for the smaller KV cache.
    "t4": {"PRINTED_AR_DTYPE": "float16", "VLLM_PRINTED_DTYPE": "float16", "VLLM_PRINTED_GPU_MEM": "0.72",
           "VLLM_PRINTED_MAX_SEQS": "4", "VLLM_PRINTED_EXTRA": "--enforce-eager", "PRINTED_AR_CONCURRENCY": "4"},
}


# Models hosted inside the Azm network by the infra team (the servers Azm-OCR uses), plus the qwen 35B-A3B text LLM.
# Keys are NOT written here: fill LLM_API_KEY, LLM_VISION_API_KEY and PRINTED_AR_API_KEY in .env by hand, and
# LLM_TEXT_MODEL with the id that scripts/smoke_hosted.py prints for the text server.
HOSTED = {
    "LLM_BASE_URL": "http://azm-llm.internal:8000/v1",
    "LLM_TEXT_MODEL": "qwen4",  # served model name (infra team, 2026-12-08)
    "LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}',  # vLLM; Ollama's switch doesn't apply
    "LLM_VISION_BASE_URL": "http://10.1.45.145:8000/v1",
    "LLM_VISION_MODEL": "Qwen/Qwen3-VL-8B-Instruct",
    "PRINTED_AR_ENABLED": "true",
    "PRINTED_AR_BACKEND": "openai",
    "PRINTED_AR_BASE_URL": "http://10.1.45.150:8000/v1",
    "PRINTED_AR_SERVED_NAME": "SalahALHaismawi/Nuqta-Arabic-OCR-4B",
    "PRINTED_AR_MAX_NEW_TOKENS": "3000",  # the server's context is 8192 tokens in total
    "OCR_BACKEND": "remote",
    "OCR_REMOTE_URL": "http://10.1.45.151:8081",
    "LLM_WORKER_THREADS": "1",  # the LLM is on another machine: overlap it with OCR
    "COMPOSE_FILE": "docker-compose.yml:docker-compose.hosted.yml",
}
HOSTED_KEYS = ("LLM_API_KEY", "LLM_VISION_API_KEY", "PRINTED_AR_API_KEY")


def settings(gpu: str | None, printed_backend: str = "openai", hosted: bool = False) -> dict[str, str]:
    """gpu: None = CPU only, else a GPU_PRESETS key."""
    values = {
        "API_KEYS": secrets.token_urlsafe(32),
        "POSTGRES_PASSWORD": secrets.token_urlsafe(32),
        "RESULT_ENCRYPTION_KEY": base64.b64encode(os.urandom(32)).decode(),
        # used only once ADMIN_USERS_FILE is set (admin dashboard, docs/DEPLOY-EC2.md)
        "ADMIN_SESSION_SECRET": secrets.token_urlsafe(32),
        "LOG_FORMAT": "json",  # .env.example says text; a server wants one JSON object per line
        # LLM on its own thread so OCR (CPU) and the LLM (Ollama) overlap; the setting's comment in .env.example
        "LLM_WORKER_THREADS": "1" if gpu else "0",
        "HANDWRITING_ENABLED": "false",  # off for now: printed documents first (not loaded, not downloaded)
        "PRINTED_AR_ENABLED": "true" if gpu else "false",
    }
    if gpu:
        values.update(GPU_PRESETS[gpu])
        values["HANDWRITING_DEVICE"] = "cuda"  # if it is turned back on: fail loudly instead of using the CPU
        values["PRINTED_AR_BACKEND"] = printed_backend
        files = "docker-compose.yml:docker-compose.gpu.yml"
        if printed_backend == "openai":
            files += ":docker-compose.printed.yml"
        else:  # plan B: the model runs in the app process, one page at a time
            values["PRINTED_AR_DEVICE"] = "cuda"
            values["PRINTED_AR_CONCURRENCY"] = "1"
        values["COMPOSE_FILE"] = files
    if hosted:
        values.update(HOSTED)
        values.update(dict.fromkeys(HOSTED_KEYS, ""))
    return values


def render(example: str, values: dict[str, str]) -> str:
    out, done = [], set()
    for line in example.splitlines():
        m = re.match(r"^#?\s*([A-Z][A-Z0-9_]*)=", line)
        if m and m.group(1) in values and m.group(1) not in done:
            key = m.group(1)
            out.append(f"{key}={values[key]}")
            done.add(key)
        else:
            out.append(line)
    missing = [k for k in values if k not in done]
    if missing:
        out += ["", "# Docker deployment (scripts/make_env.py)"] + [f"{k}={values[k]}" for k in missing]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="no GPU: base compose file only, printed model off")
    parser.add_argument("--gpu", choices=sorted(GPU_PRESETS), default="l4", help="GPU preset (default: l4)")
    parser.add_argument("--printed-backend", choices=["openai", "transformers"], default="openai",
                        help="openai (default): Nuqta on vLLM (docker-compose.printed.yml); transformers: in the app")
    parser.add_argument("--hosted", action="store_true",
                        help="models hosted in the Azm network: no Ollama/vLLM here (docker-compose.hosted.yml)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing .env")
    args = parser.parse_args()

    target, example = ROOT / ".env", ROOT / ".env.example"
    if target.exists() and not args.force:
        print(f"{target} already exists; not touching it (use --force to replace it, which changes every secret).",
              file=sys.stderr)
        return 1
    values = settings(None if args.cpu or args.hosted else args.gpu, args.printed_backend, args.hosted)
    target.write_text(render(example.read_text(encoding="utf-8"), values), encoding="utf-8")
    target.chmod(0o600)
    print(f"wrote {target} (mode 600)")
    print(f"API key (send it as the X-Api-Key header; it is also in .env): {values['API_KEYS']}")
    if args.hosted:
        print("Now fill in .env: " + ", ".join(HOSTED_KEYS) + " (from the infra team) and LLM_TEXT_MODEL "
              "(the id scripts/smoke_hosted.py prints for the text server).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
