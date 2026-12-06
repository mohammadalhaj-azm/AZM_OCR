#!/bin/sh
# Deploy an image that GitHub Actions already built and pushed (.github/workflows/build.yml) to the cluster in
# kubectl's current context. Run from anywhere.
#   GHCR_USER=<github user> GHCR_TOKEN=<PAT with read:packages> sh deploy/k8s/deploy.sh <tag>
# <tag> = the 7-character commit sha (or latest). GHCR_USER/GHCR_TOKEN are only needed the first time (they create
# the pull secret ghcr-credentials) or to replace it. Needs kubectl.
set -e
cd "$(dirname "$0")/../.."
TAG="${1:?usage: deploy.sh <tag>}"
IMAGE="${IMAGE:-ghcr.io/azm-tech/azm-ocr-platform:$TAG}"
NS=azm-ocr

# Pull secret for the private image (namespace azm-ocr itself already exists and is not touched).
if [ -n "$GHCR_TOKEN" ]; then
  kubectl -n "$NS" create secret docker-registry ghcr-credentials --docker-server=ghcr.io \
    --docker-username="${GHCR_USER:?set GHCR_USER}" --docker-password="$GHCR_TOKEN" \
    --dry-run=client -o yaml | kubectl apply -f -
elif ! kubectl -n "$NS" get secret ghcr-credentials >/dev/null 2>&1; then
  echo "Secret ghcr-credentials is missing: set GHCR_USER and GHCR_TOKEN (PAT with read:packages)" >&2
  exit 1
fi

# All settings and secrets: deploy/hosted.env -> Secret ocr-env (never committed as a manifest)
kubectl -n "$NS" create secret generic ocr-env --from-env-file=deploy/hosted.env \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f deploy/k8s/networkpolicy.yaml -f deploy/k8s/postgres.yaml
kubectl -n "$NS" rollout status statefulset/postgres --timeout=300s
sed "s|__IMAGE__|$IMAGE|" deploy/k8s/app.yaml | kubectl apply -f -
kubectl -n "$NS" rollout status deployment/ocr-platform --timeout=600s
echo "Deployed $IMAGE. Check: kubectl -n $NS port-forward svc/ocr-platform 8000:8000 & curl http://127.0.0.1:8000/health"
