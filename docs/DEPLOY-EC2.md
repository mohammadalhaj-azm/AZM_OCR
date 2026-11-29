# Deploying on AWS EC2 (g6, NVIDIA L4 24 GB, Ubuntu 22.04)

A test deployment of the whole service on one GPU instance: the API, PostgreSQL, Ollama (`qwen3:8b`,
`qwen3-vl:8b-instruct`) and the experimental printed Arabic model (Nuqta on vLLM). It uses `docker-compose.yml` +
`docker-compose.gpu.yml` + `docker-compose.printed.yml`. The handwriting model is **off for now** (printed documents
first): it is not downloaded and not loaded.

What runs where:

| Part | Runs on |
|---|---|
| PaddleOCR (printed text) | GPU (the GPU image has `paddlepaddle-gpu`; `OCR_DEVICE=cpu` in `.env` moves it back to the CPU) |
| Ollama: text LLM + vision fallback | GPU |
| Printed Arabic model, Nuqta-Arabic-OCR-4B (`/v1/printed/extract-and-answer`) | GPU, its own vLLM container (bfloat16) |
| Handwriting model (`/v1/handwriting`) | off for now (`HANDWRITING_ENABLED=false`) |
| PostgreSQL | CPU, `postgres-data` volume |

g6.xlarge, 2xlarge, 4xlarge and 8xlarge all have the same single L4; they differ in CPU and RAM. With OCR on the GPU
the CPU still renders the PDF pages and runs the API, and it carries the OCR again if you set `OCR_DEVICE=cpu`.

| Instance | vCPU / RAM | |
|---|---|---|
| g6.xlarge | 4 / 16 GB | too small: OCR is slow and RAM is tight |
| **g6.2xlarge** | 8 / 32 GB | good for testing |
| g6.4xlarge | 16 / 64 GB | more OCR throughput (raise `OCR_ENGINES` in `.env`) |

These files were written without access to a GPU machine. **Nothing here has been run on a g6 yet.** Check each step's
output as you go.

## 1. Launch the instance (AWS console)

1. **GPU quota.** New accounts often have a quota of 0 for GPU instances. Open *Service Quotas → Amazon EC2 →
   "Running On-Demand G and VT instances"* and make sure it is at least the vCPU count of your size (8 for g6.2xlarge).
   Request an increase if not. It can take a while to be approved.
2. **AMI.** Either one works:
   - **Recommended:** *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*. Find it in the AMI catalog by
     searching for "Deep Learning Base OSS Nvidia Driver GPU AMI Ubuntu 22.04". It comes with the NVIDIA driver and
     usually Docker and the container toolkit too.
   - plain *Ubuntu Server 22.04 LTS*. Step 3 installs the driver (one extra reboot).
3. **Instance type:** g6.2xlarge (see above).
4. **Key pair:** create one or pick one, and keep the `.pem` file.
5. **Storage:** **150 GiB gp3** for the root volume. The images (CUDA torch, Paddle), the Ollama models (~12 GB), the
   handwriting model (~7.5 GB) and PostgreSQL don't fit in the default size.
6. **Security group:** inbound **SSH (22) from "My IP" only**. Do **not** open port 8000: the API is published on
   the server's `127.0.0.1` only, and you reach it through an SSH tunnel (step 7).

## 2. Connect and get the code

From your laptop (PowerShell). If ssh complains that the key's permissions are too open, restrict the file first:
```powershell
icacls C:\path\to\key.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
ssh -i C:\path\to\key.pem ubuntu@<public-ip>
```
On the server:
```bash
git clone -b <your-branch> <your-repo-url> ocr     # private repo: GitHub user name + a personal access token
cd ocr
```

## 3. Prepare the host (driver, Docker, NVIDIA Container Toolkit)

```bash
bash scripts/ec2_setup.sh
```
- If it installs the driver, it says so and stops. Run `sudo reboot`, reconnect, `cd ocr`, and run it again.
- It ends by running `nvidia-smi` **inside a container**. You should see the "NVIDIA L4" with about 23 GB of memory.
  The "CUDA Version" at the top right must be **12.6 or higher** (the handwriting model's torch is built for CUDA
  12.6).
- If it added you to the `docker` group, run `newgrp docker` (or log out and back in) so `docker` works without sudo.

## 4. Create `.env`

```bash
python3 scripts/make_env.py
```
This writes `.env` (mode 600) from `.env.example` with new secrets: `API_KEYS`, `POSTGRES_PASSWORD`,
`RESULT_ENCRYPTION_KEY`. It also sets `COMPOSE_FILE` so every `docker compose` command uses the GPU and printed files,
the GPU preset of the printed model (`--gpu l4`, the default; `--gpu t4` for a Tesla T4, section 12), and
`HANDWRITING_ENABLED=false`. **Copy the API key it prints.** You need it for every
request. It is also in `.env` (`grep ^API_KEYS .env`).

Keep `.env` on the server and back it up somewhere safe. If you lose `RESULT_ENCRYPTION_KEY`, the stored results can't
be read. Running `make_env.py --force` later replaces every secret. Only do that before the database exists, or after
`docker compose down -v`, which deletes everything.

## 5. Download the models, build, start

```bash
docker compose --profile setup run --rm ollama-pull          # qwen3:8b + qwen3-vl:8b-instruct (one time)
docker compose build                                         # first build is slow: Paddle, CUDA torch, OCR models
docker compose --profile setup run --rm printed-pull         # printed Arabic model, ~10 GB (one time, after build)
docker compose up -d                                         # the app waits until vllm-printed is healthy
```
Only `ollama-pull`, `printed-pull` and the build need the internet. At runtime, Ollama and PostgreSQL have no
internet route, and the app runs with `HF_HUB_OFFLINE=1`.

## 6. Check it

```bash
docker compose ps                                  # app "healthy" after ~1-2 min; postgres healthy; ollama up
docker compose logs --tail 50 app                  # a configuration problem shows up here as "refusing to start: ..."
curl -s http://127.0.0.1:8000/health; echo         # "status":"ok"; llm.textModel, llm.visionModel, ocr.modelsPresent true
curl -s http://127.0.0.1:8000/health/printed; echo   # enabled, reachable, modelServed: true
```
Send one document (step 7). Then check that the models really are on the GPU:
```bash
docker compose exec ollama ollama ps               # PROCESSOR column: "100% GPU" (not "CPU" or a split)
nvidia-smi                                         # memory in use; vllm-printed reserves ~13 GB at start (L4)
docker compose logs app | grep "OCR models loaded" # "OCR models loaded on gpu:0" (once per OCR engine)
docker compose exec app uv run --no-sync python -c "import paddle; paddle.utils.run_check()"   # Paddle sees the GPU
```
The admin dashboard (AI models page, OCR card) shows the same device. To compare, run one scanned PDF with the default
(GPU), then with `OCR_DEVICE=cpu` in `.env` (`docker compose up -d` to apply), and compare `timings.ocr` in the two
results.

## 7. Test from your laptop

Open a tunnel and leave that window open:
```powershell
ssh -i C:\path\to\key.pem -N -L 8000:127.0.0.1:8000 ubuntu@<public-ip>
```
In another PowerShell window:
```powershell
$KEY = "<the API key from step 4>"
curl.exe -H "X-Api-Key: $KEY" -F "file=@D:\private\scan.pdf" http://127.0.0.1:8000/v1/extract        # text only
curl.exe -H "X-Api-Key: $KEY" -F "file=@D:\private\id.jpg"  http://127.0.0.1:8000/v1/documents      # -> jobId
curl.exe -H "X-Api-Key: $KEY" "http://127.0.0.1:8000/v1/jobs/<jobId>?wait=30"
curl.exe -H "X-Api-Key: $KEY" -F "file=@D:\private\note.jpg" http://127.0.0.1:8000/v1/handwriting
```
The handwriting model loads on the first `/v1/handwriting` request, so that request is slower than the ones after it.

## 8. Admin dashboard (`/admin`)

`/admin` answers 404 until `ADMIN_USERS_FILE` is set. The users file holds only scrypt password hashes. Put it in
`config/local/` on the server: that folder is git-ignored and mounted into the container (`docker-compose.yml`).

```bash
cd ~/ocr
# 1. a password hash (asks for the password, at least 12 characters; nothing is stored yet)
docker compose exec app uv run --no-sync python -c   "import getpass; from app.admin.auth import hash_password; print(hash_password(getpass.getpass('Password: ')))"

# 2. the users file: paste the hash printed above
nano config/local/admins.yaml
```
```yaml
admins:
  admin:
    name: "Admin"
    role: admin
    password_scrypt: "scrypt$16384$8$1$...the hash..."
```
```bash
# 3. turn it on (.env from make_env.py already has ADMIN_SESSION_SECRET; older ones need it added)
grep -q '^ADMIN_SESSION_SECRET=' .env || echo "ADMIN_SESSION_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
echo 'ADMIN_USERS_FILE=/app/config/local/admins.yaml' >> .env
docker compose up -d
```
Open **http://localhost:8000/admin** through the SSH tunnel (step 7). Use `localhost`: in production mode the
session cookie is `Secure`, and browsers accept that over plain HTTP only for `localhost`. Adding or changing users
in `admins.yaml` later needs no restart, because the file is re-read when it changes.

## 9. Day to day

| Task | Command |
|---|---|
| Deploy new code | `git pull && docker compose up -d --build` |
| Logs | `docker compose logs -f app` |
| Stop (keeps data and models) | `docker compose down` |
| Start again | `docker compose up -d` |
| **Delete everything** (database, models) | `docker compose down -v`. Only if you mean it |

**Stop the EC2 instance** when you are not testing: a running g6 costs money every hour. A stopped instance only costs
its disk. The data, models and `.env` survive a stop and start. The public IP changes unless you attach an Elastic IP.

## 10. First run of extract-and-answer (experimental)

None of this has run on a GPU yet. After `docker compose up -d` with the new code (Ollama is recreated, because
`OLLAMA_CONTEXT_LENGTH` was added):
1. Send one printed and one handwritten document to `POST /v1/extract-and-answer` with a question each, and fetch the
   results with `GET /v1/jobs/<jobId>?wait=30` (README, "Extract and answer").
2. While they run: `docker compose exec ollama ollama ps`. CONTEXT should be 16384 and PROCESSOR `100% GPU`. A
   CPU/GPU split means VRAM is short (sherif-v3, Paddle and qwen3 share the L4): check `nvidia-smi`, then lower
   `OLLAMA_CONTEXT_LENGTH` (and `ANSWER_CHUNK_CHARS` / `ANSWER_CONTEXT_CHARS` with it).
3. In the results, check `correction.status` (`done`) and that no `review` item says the output was cut off. If the
   text model fails on long pages, lower `ANSWER_CHUNK_CHARS`.
4. Calibrate the routing on 20+ labeled pages of your own (README, "Calibrate the routing"). `eval/` is not in the
   image, so mount it with the samples (the output folder must be writable by the container's `app` user):
   ```bash
   docker compose run --rm --no-deps -v "$PWD/eval:/app/eval:ro" -v /home/ubuntu/routing-samples:/samples \
     app uv run --no-sync python -m eval.run_routing_eval /samples --vision --out /samples/out
   ```
   Then set the `ROUTING_*` values in `.env` from `/home/ubuntu/routing-samples/out/report.md`. (Not tried on the
   server yet: if the mount or permissions fail, paste the error.)

## 11. Printed Arabic/English: first run (experimental)

`POST /v1/printed/extract-and-answer` routes every scanned page by its language: Arabic pages are read by
[Nuqta-Arabic-OCR-4B](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B) (Apache-2.0, pinned to
`PRINTED_AR_REVISION`) and cross-checked with PaddleOCR, English pages by PaddleOCR. Then the questions are answered
by qwen3 from the document only (README, "Printed extract-and-answer").

**Not verified yet** (nothing here has run on a GPU):
- vLLM `v0.32.0` serving this checkpoint (a Qwen3.5-4B with 34 decoder layers instead of 32). The model card says
  `vllm serve` works but not with which version.
- The memory shares (`VLLM_PRINTED_GPU_MEM`) and every speed figure.
- The language thresholds (`PRINTED_AR_MIN_*`) and the cross-check threshold (`PRINTED_LINE_AGREE_MIN`).
- The model's benchmark numbers: they are its authors' own.

Steps:
1. `docker compose logs -f vllm-printed` on the first start: the model loads (a few minutes), then a line with the
   KV cache size, then `Application startup complete`. An error about the architecture (`Qwen3_5ForConditionalGeneration`)
   or a kernel means this vLLM version can't serve it: paste the log.
2. `nvidia-smi`: vllm-printed holds about `VLLM_PRINTED_GPU_MEM` x 24 GB. Send a document to
   `/v1/extract-and-answer` or this endpoint with a question, then `docker compose exec ollama ollama ps`: qwen3
   should still be `100% GPU`. If it is split, lower `VLLM_PRINTED_GPU_MEM` (vLLM refuses to start if the weights
   and a minimal KV cache don't fit: then raise it again) or `OLLAMA_CONTEXT_LENGTH`.
3. From the repo folder on the server (host python3, no uv):
   ```bash
   python3 scripts/smoke_printed.py /path/to/contract.pdf -q "ما هو مبلغ الإيجار؟" -q "What is the contract number?"
   ```
   It prints, per page: the language, the engine, the agreement of the two readings and the routing signals; then
   the review items per category, the timings (`nuqta` = model time summed over pages, `nuqtaPages`) and the
   answers. `--full` prints the whole result (document text).
   Born-digital Arabic PDFs (e.g. Nafith promissory notes) have a text layer, and those layers are usually broken
   (words reversed or split). With the default `PRINTED_TEXT_LAYER=ocr_arabic`, such pages are rendered and read by
   Nuqta. `route.engines` is then `["nuqta", "paddleocr", "text_layer"]` and `timingsMs.nuqtaPages` > 0. If a page
   still shows `"method": "text_layer"` with broken Arabic, the server runs an older build.
4. Read every review item of the first documents next to the scan. `value_mismatch` (a number, date or ID only one
   reader saw) matters most. Many `line_disagreement` items on clean pages, where Nuqta is right, mean
   `PRINTED_LINE_AGREE_MIN` is too strict for your documents. Note what you find before changing it.

## 12. Tesla T4 (16 GB)

```bash
python3 scripts/make_env.py --gpu t4
```
This sets `float16` (Turing has no bfloat16), `VLLM_PRINTED_GPU_MEM=0.72` (~11 GB), `--enforce-eager` and 4 pages at
once. The 9.5 GB of weights leave little room. qwen3:8b won't fit next to it and Ollama runs it partly on the CPU
(slower answers). `LLM_TEXT_MODEL=qwen3:4b` in `.env` (and `ollama pull qwen3:4b`) keeps it on the GPU.

**Unverified on a T4:** Qwen3.5's Gated-DeltaNet layers in vLLM on Turing (sm75) in float16. If vLLM fails to start
there (`docker compose logs vllm-printed`), use plan B: the model runs inside the app, one page at a time:
```bash
python3 scripts/make_env.py --gpu t4 --printed-backend transformers --force   # NEW secrets: only before the
                                                                              # database exists, else edit .env:
#   COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml   (without docker-compose.printed.yml)
#   PRINTED_AR_BACKEND=transformers  PRINTED_AR_DTYPE=float16  PRINTED_AR_DEVICE=cuda  PRINTED_AR_CONCURRENCY=1
docker compose up -d
curl -s http://127.0.0.1:8000/health/printed; echo   # depsInstalled, modelDownloaded: true; loaded after 1st page
```
The same `printed-pull` download serves both modes. fp16 overflow in this model (garbled or empty output) is also
unverified: compare a few pages with the L4 results if you can.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `could not select device driver "nvidia"` | The container toolkit is missing or not configured: run `bash scripts/ec2_setup.sh` again |
| app keeps restarting | `docker compose logs app`: the "refusing to start" line lists every unsafe setting |
| `/health` 503, `textModel: false` | Ollama models missing (step 5 `ollama-pull`), or Ollama still starting |
| `/v1/handwriting` 503 `handwriting_unavailable` | The message says why. `modelDownloaded: false` means run `handwriting-pull`. "no CUDA device" means the app container has no GPU: check `COMPOSE_FILE` in `.env` and `docker compose config` |
| `/health/printed` `reachable: false` | vllm-printed is still loading or crashed: `docker compose logs vllm-printed`. Arabic pages meanwhile fall back to PaddleOCR with the warning `printed_ar_unavailable` (or fail the job with `PRINTED_AR_FALLBACK=fail`) |
| vllm-printed: `not found` / revision errors offline | The model isn't in the `hf-models` volume at `PRINTED_AR_REVISION`: run `printed-pull` |
| `ollama ps` shows CPU or a split | Not enough free VRAM: check `nvidia-smi`; keep `OLLAMA_MAX_LOADED_MODELS=1`; lower `OLLAMA_CONTEXT_LENGTH` |
| extract-and-answer: `correction.status` `unavailable`, review says the text model failed | `docker compose logs app` for `llm page_correction ... ok=False`. A reply cut off at `ANSWER_MAX_TOKENS`: lower `ANSWER_CHUNK_CHARS`. Timeouts: raise `ANSWER_TIMEOUT_S` |
| Build fails | Paste the error. The Docker files haven't been built on a GPU host before this deployment |
| `ImportError: libcuda.so.1` | The GPU build of Paddle was imported in a container without a GPU. At runtime: the app container has no GPU (check `COMPOSE_FILE` and `docker compose config`). `OCR_DEVICE=cpu` doesn't avoid it in the GPU image |
| Log says `OCR models loaded on cpu` | The container sees no GPU (same checks as for "no CUDA device" above), or the image was built without `PADDLE_GPU`: rebuild with `docker compose build` |
| OCR fails on the GPU (a CUDA / cuDNN error in `docker compose logs app`) | `paddlepaddle-gpu` uses torch's CUDA libraries, which are newer minor versions than the ones Paddle pins (see the Dockerfile). Paste the error; meanwhile `OCR_DEVICE=cpu` in `.env` and `docker compose up -d` |
