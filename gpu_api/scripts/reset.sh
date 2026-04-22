#!/usr/bin/env bash
set -euo pipefail

# Stop, disable, and remove all GPU worker unit files.

BASE_DIR="/etc/systemd/system"

echo "[reset] Stopping and disabling workers..."
for i in {0..3}; do
  sudo systemctl stop "gpu-model-worker-$i.service" || true
  sudo systemctl disable "gpu-model-worker-$i.service" || true
done

echo "[reset] Removing unit files..."
for i in {0..3}; do
  sudo rm -f "$BASE_DIR/gpu-model-worker-$i.service"
done

echo "[reset] Reloading systemd..."
sudo systemctl daemon-reload

echo "[reset] Done."
