---
description: Deploy the repository to the Raspberry Pi
---

Sync the current repository to the Raspberry Pi using `rsync` to keep transfer times low by only updating changed files, then restart the Docker containers on the Pi.

1. Sync the repository files to the Raspberry Pi
```bash
rsync -avz --exclude '.git/' --exclude 'venv/' --exclude '__pycache__/' --exclude '.DS_Store' ./ pi@raspberrypi:~/Ollama-Observability/
```

2. Rebuild and restart the Docker containers on the Raspberry Pi
```bash
ssh pi@raspberrypi "cd ~/Ollama-Observability && sudo docker compose up -d --build"
```
