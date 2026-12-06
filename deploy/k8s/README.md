# Kubernetes deployment

Replaces `deploy/up.sh` (Docker Compose, for a VM). Namespace `azm-ocr-platform`, separate from `azm-ocr` (a different application: azm-ocr-api / layout / templates).

Image: private `ghcr.io/azm-tech/azm-ocr-platform:<7-char commit sha>`, built by GitHub Actions
(`.github/workflows/build.yml`) on every push to `main` (or run it by hand: Actions → build-image → Run workflow).

1. **One-time:** after the first build, GitHub → org `Azm-Tech` → Packages → `azm-ocr-platform` → Package settings:
   check visibility is **Private**. Create a pull token: a classic PAT with scope `read:packages` (authorize it for SSO
   if the org requires it).
2. **Deploy** (needs only `kubectl` pointed at the cluster):
```sh
GHCR_USER=<github user> GHCR_TOKEN=<PAT> sh deploy/k8s/deploy.sh <sha>     # first time: creates ghcr-credentials
sh deploy/k8s/deploy.sh <sha>                                               # later
```
`<sha>` = `git rev-parse --short HEAD` of the commit that was built. Rollback: `kubectl -n azm-ocr-platform rollout undo deploy/ocr-platform`.

| File | What |
|---|---|
| `namespace.yaml` | namespace |
| `postgres.yaml` | PostgreSQL 17, StatefulSet + 20Gi PVC, Service `postgres` |
| `app.yaml` | Deployment `ocr-platform` (2 replicas) + Service `ocr-platform:8000` |
| `deploy.sh` | creates Secrets `ghcr-credentials` and `ocr-env` (from `deploy/hosted.env`), applies, waits |

Check: `kubectl -n azm-ocr-platform port-forward svc/ocr-platform 8000:8000`, then `curl http://127.0.0.1:8000/health`.
Update: `sh deploy/k8s/deploy.sh <new-tag>` (DB kept). Logs: `kubectl -n azm-ocr-platform logs deploy/ocr-platform`.

Notes:
- No NetworkPolicies: the namespace has none. If a default-deny is added later, allow egress to DNS, `postgres:5432`,
  `10.1.45.145/.150:8000`, `10.1.45.151:8081` and the text LLM (`azm-llm.internal`).
- Postgres PVC uses StorageClass `alicloud-disk-topology-alltype` (the cluster has no default class).
- Pods must reach `azm-llm.internal:8000`, `10.1.45.145:8000`, `10.1.45.150:8000`, `10.1.45.151:8081`.
- No Ingress/LoadBalancer yet: add one for callers outside the cluster (the Service is ClusterIP).
- Never change `RESULT_ENCRYPTION_KEY` / `POSTGRES_PASSWORD` once the DB exists.
- Resource requests/limits and the PVC size are starting values, not measured.
