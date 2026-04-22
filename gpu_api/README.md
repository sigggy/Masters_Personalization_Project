# LoRA GPU Workers (scripts-first)

Cheat-sheet for creating, refreshing, and removing the systemd GPU workers. Commands assume you are in `gpu_api/`.

## Build worker unit files and start all workers
```bash
bash scripts/setup.sh
```

## Update after pulling new Python code
```bash
git pull
bash scripts/update.sh
```

## View all worker logs at once
```bash
sudo journalctl -u "gpu-model-worker-*.service" -f -o short-iso
```

## Hard reset (stop, disable, remove all workers)
```bash
bash scripts/reset.sh
```
