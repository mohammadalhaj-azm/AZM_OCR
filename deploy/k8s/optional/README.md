# Optional manifests (not deployed)

Nothing here is listed in `../base/kustomization.yaml` or an overlay, so ArgoCD doesn't apply it. Each file is a
reviewed starting point from the production audit (`docs/PRODUCTION-AUDIT-2026-12-08.md`, Phases 0 and 6). To use
one, add it to an overlay's `resources:` (or `patches:`) after review.

| File | What it does | Before enabling |
|---|---|---|
| `ingress-public-v1-only.yaml` | Replaces the public ingress: only `/v1/*` and `/health/*` are reachable from the internet; `/admin`, `/metrics`, `/docs`, `/openapi.json` are not | Give operators another way in (VPN, `kubectl port-forward`, an internal ingress) |
| `worker.yaml` | A second Deployment `azm-ocr-worker` with `SERVICE_ROLE=worker`: processes jobs and sends webhooks | Enable together with `api-role-patch.yaml`; size its resources (OCR is CPU-heavy) |
| `api-role-patch.yaml` | Sets `SERVICE_ROLE=api` on `azm-ocr-platform`: it serves requests only | Needs `JOB_STORE=postgres` (already set) and the worker Deployment running |
| `hpa.yaml` | Scales the API on CPU (2-6) and the workers on CPU (1-4) | metrics-server in the cluster; CPU requests measured (`kubectl top`), not the 250m placeholder |
| `pdb.yaml` | Keeps at least one API pod during node drains | 2+ API replicas |
| `networkpolicy.yaml` | Only the app and worker pods may connect to Postgres | A CNI that enforces NetworkPolicy |

Rotating `RESULT_ENCRYPTION_KEY` (Phase 0): put the new key in `RESULT_ENCRYPTION_KEY` and the old one in
`RESULT_ENCRYPTION_OLD_KEYS` in Secret `ocr-env`, restart, run `python -m app.cli reseal` once in a pod, then remove
`RESULT_ENCRYPTION_OLD_KEYS`.
