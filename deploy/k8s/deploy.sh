#!/bin/sh
# Build, push and deploy to the cluster in kubectl's current context. Run from anywhere.
#   sh deploy/k8s/deploy.sh <tag>          build + push + deploy
#   SKIP_BUILD=1 sh deploy/k8s/deploy.sh <tag>   deploy an image that is already pushed
# Needs: docker (logged in to the registry), kubectl, python3.
set -e
cd "$(dirname "$0")/../.."
TAG="${1:?usage: deploy.sh <tag>}"
REGISTRY="${REGISTRY:-production-acr-registry-vpc.me-central-1.cr.aliyuncs.com}"
IMAGE="${IMAGE:-$REGISTRY/azm-ocr/ocr-platform:$TAG}"
NS=azm-ocr

if [ -z "$SKIP_BUILD" ]; then
  docker build --platform linux/amd64 -t "$IMAGE" .
  docker push "$IMAGE"
fi

# Namespace azm-ocr and the registry pull secret acr-credentials already exist; neither is touched.

# All settings and secrets: deploy/hosted.env -> Secret ocr-env (never committed as a manifest)
kubectl -n "$NS" create secret generic ocr-env --from-env-file=deploy/hosted.env \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f deploy/k8s/networkpolicy.yaml -f deploy/k8s/postgres.yaml
kubectl -n "$NS" rollout status statefulset/postgres --timeout=300s
sed "s|__IMAGE__|$IMAGE|" deploy/k8s/app.yaml | kubectl apply -f -
kubectl -n "$NS" rollout status deployment/ocr-platform --timeout=600s
echo "Deployed $IMAGE. Check: kubectl -n $NS port-forward svc/ocr-platform 8000:8000 & curl http://127.0.0.1:8000/health"
