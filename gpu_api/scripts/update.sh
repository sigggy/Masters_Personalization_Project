#!/usr/bin/env bash
set -euo pipefail

# Refresh code (git pull) and restart all workers.

cd "$(dirname "$0")/.."

echo "[update] Pulling latest code..."
git pull

echo "[update] Restarting workers..."
sudo systemctl daemon-reload
for i in {0..3}; do
  sudo systemctl restart "gpu-model-worker-$i.service"
done

echo "[update] Done."
