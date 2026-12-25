#!/bin/sh
set -eu
bench_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$bench_dir/.."
test -f docker-compose.yml || { echo "Поместите папку table9_auto рядом с docker-compose.yml." >&2; exit 1; }
if [ ! -f .env ]; then cp .env.example .env; fi
docker compose -f docker-compose.yml -f compose.experiment.yml up -d --wait --wait-timeout 600 bench-db
docker compose -f docker-compose.yml -f compose.experiment.yml run --build --rm --no-deps -T --entrypoint python --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$bench_dir:/bench" api /bench/paired.py
