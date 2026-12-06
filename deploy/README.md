# Deploying the OCR service (hosted Azm models)

Everything is already configured in [`hosted.env`](hosted.env): model URLs and keys, database password, encryption
key, API key and the admin dashboard. Nothing needs editing.

## Deploy

On a Linux x86_64 server inside the Azm network, with Docker and Docker Compose **2.24.4 or later**:

```sh
git clone <repo> && cd <repo>
sh deploy/up.sh
```
`deploy/up.sh` runs:
`docker compose -f docker-compose.yml -f docker-compose.hosted.yml --env-file deploy/hosted.env up -d --build`

Check that it's running:
```sh
curl http://127.0.0.1:8000/health        # "status": "ok" = OCR service and text LLM reachable
python3 scripts/smoke_hosted.py          # one test call to every hosted model (prints status only)
```

**Update to a new version:** `git pull && sh deploy/up.sh`. The database (Docker volume `postgres-data`) is kept.

## What the server needs

| Need | Why |
|---|---|
| Internet (or a mirror) **while building** | Python packages, base images and the PaddleOCR models are downloaded into the image |
| Reach `azm-llm.internal:8000` (DNS must resolve) | text LLM `qwen4-35b-a3b` |
| Reach `10.1.45.145:8000`, `10.1.45.150:8000`, `10.1.45.151:8081` | Qwen3-VL, Nuqta, PaddleOCR layout service |
| Port `8000` open to the systems that call the service | the API and the admin dashboard (change with `APP_PORT=9000 sh deploy/up.sh`) |

## Access

| What | Where | Credentials |
|---|---|---|
| API | `http://<server>:8000/v1/...`, header `X-Api-Key` | `Am-WocpKg6C94S_cG-YaYAmxaWp_ktaw5-oqILXXRGA` (= `API_KEYS` in hosted.env) |
| Admin dashboard | `http://<server>:8000/admin` | user `admin`, password `PjqDG8wTvBP4lXPKACaItJv5` |
| API docs | `http://<server>:8000/docs` | none |

## What runs where

| Part | Runs on |
|---|---|
| OCR API, job worker, admin dashboard | container `app` (this repository) |
| PostgreSQL (jobs, results encrypted with `RESULT_ENCRYPTION_KEY`) | container `postgres`, volume `postgres-data` |
| Text LLM `qwen4-35b-a3b` | `http://azm-llm.internal:8000/v1` (hosted) |
| Vision LLM `Qwen/Qwen3-VL-8B-Instruct` | `http://10.1.45.145:8000/v1` (hosted) |
| Printed Arabic OCR `SalahALHaismawi/Nuqta-Arabic-OCR-4B` | `http://10.1.45.150:8000/v1` (hosted) |
| PaddleOCR (PP-OCRv5 layout service) | `http://10.1.45.151:8081` (hosted) |

## Never change after the first start

`RESULT_ENCRYPTION_KEY` and `POSTGRES_PASSWORD` in `hosted.env`: with new values, stored results can't be read and the
database refuses the password.

## If something fails

- `docker compose -f docker-compose.yml -f docker-compose.hosted.yml --env-file deploy/hosted.env logs app --tail 100`
- `"refusing to start"` in the log: the message lists the setting that is wrong.
- `/health` says `"textModel": false`: the text LLM server is unreachable from the container, or doesn't serve `qwen4-35b-a3b`.
  `scripts/smoke_hosted.py` shows which.
- Jobs fail with `ocr_unavailable`: the PaddleOCR layout service (`10.1.45.151:8081`) is unreachable.
- Jobs fail with `printed_ar_unavailable`: the Nuqta server (`10.1.45.150:8000`) is unreachable.
