#!/bin/sh
# Build and start the service with the hosted Azm models (deploy/README.md). Run from anywhere.
set -e
cd "$(dirname "$0")/.."
docker compose -f docker-compose.yml -f docker-compose.hosted.yml --env-file deploy/hosted.env up -d --build
echo "Started. Check: curl http://127.0.0.1:${APP_PORT:-8000}/health"
