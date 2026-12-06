# Kubernetes deployment

Replaces `deploy/up.sh` (Docker Compose, for a VM). Namespace `azm-ocr` (shared with azm-ocr-api / layout / templates, which are not touched).

1. The image is built by Alibaba ACR (no local Docker): in repository `azm-ocr/ocr-platform` create a build from this
   git repo: Dockerfile `Dockerfile`, context = repo root, platform `linux/amd64`, internet access for the build
   (Python packages and OCR models are downloaded into the image), tag e.g. `v1`.
2. Deploy (only needs `kubectl` pointed at the cluster):
```sh
SKIP_BUILD=1 sh deploy/k8s/deploy.sh v1
```
Without `SKIP_BUILD=1` the script builds and pushes locally instead (needs Docker logged in to the registry).
Image: `$REGISTRY/azm-ocr/ocr-platform:<tag>` (override with `REGISTRY=` or `IMAGE=`).

| File | What |
|---|---|
| `networkpolicy.yaml` | the namespace is deny-by-default: allows our pods to reach Postgres, the model servers, DNS |
| `postgres.yaml` | PostgreSQL 17, StatefulSet + 20Gi PVC, Service `postgres` |
| `app.yaml` | Deployment `ocr-platform` (2 replicas) + Service `ocr-platform:8000` |
| `deploy.sh` | creates Secret `ocr-env` from `deploy/hosted.env`, applies, waits |

Check: `kubectl -n azm-ocr port-forward svc/ocr-platform 8000:8000`, then `curl http://127.0.0.1:8000/health`.
Update: `sh deploy/k8s/deploy.sh <new-tag>` (DB kept). Logs: `kubectl -n azm-ocr logs deploy/ocr-platform`.

Notes:
- Pods must reach `azm-llm.internal:8000`, `10.1.45.145:8000`, `10.1.45.150:8000`, `10.1.45.151:8081`.
- No Ingress/LoadBalancer yet: add one for callers outside the cluster (the Service is ClusterIP).
- Never change `RESULT_ENCRYPTION_KEY` / `POSTGRES_PASSWORD` once the DB exists.
- Resource requests/limits and the PVC size are starting values, not measured.
