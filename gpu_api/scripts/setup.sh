#!/usr/bin/env bash
set -euo pipefail

# Builds/refreshes systemd unit files for GPU workers and starts them.

BASE_DIR="/etc/systemd/system"
WORKING_DIR="/home/jacksigler/SN-personalization/gpu_api"
PYTHON_BIN="$WORKING_DIR/venv/bin/python"

echo "[setup] Writing unit files..."
for i in {0..3}; do
  SERVICE_FILE="$BASE_DIR/gpu-model-worker-$i.service"
  PORT=$((12000 + i))
  GPU=$i

  sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=GPU Model Worker $i
After=network.target nvidia-persistenced.service
Requires=nvidia-persistenced.service

[Service]
Type=simple
WorkingDirectory=$WORKING_DIR
Environment=PORT=$PORT
Environment=CUDA_VISIBLE_DEVICES=$GPU
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=$PYTHON_BIN main.py
User=root
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl enable "gpu-model-worker-$i.service"
done

echo "[setup] Reloading systemd..."
sudo systemctl daemon-reload

echo "[setup] Starting workers..."
for i in {0..3}; do
  sudo systemctl restart "gpu-model-worker-$i.service"
done

echo "[setup] Done."
