# Ollama Observability for Raspberry Pi

A lightweight, robust observability stack designed to monitor Ollama inference performance. This setup is specifically optimized for low-resource environments like the **Raspberry Pi 3B+ (1GB RAM)**.

## 🏗️ Architecture

This project uses an intermediary proxy to "tap" into the communication between your Agent (e.g., PicoClaw) and your Ollama server.

```mermaid
graph TD
    subgraph "Raspberry Pi (PicoClaw & Observability)"
        A[PicoClaw App] -->|Inference Request| B(Ollama Proxy :8000)
        B -->|Exposes /metrics| C[(VictoriaMetrics)]
        C -->|Data Source| D[Grafana :3000]
    end
    
    subgraph "Mac Studio (Inference Runtime)"
        B -->|Forwards over LAN| E[Ollama :11434]
        E -->|Returns JSON/SSE + Stats| B
    end
```

## 🚀 Components

1.  **Ollama Proxy (Python/FastAPI)**:
    *   Intercepts requests to calculate exact token usage and latency.
    *   Supports native Ollama APIs (`/api/generate`, `/api/chat`).
    *   Supports OpenAI-compatible APIs (`/v1/chat/completions`).
    *   Handles both standard and streaming (SSE) responses.
2.  **VictoriaMetrics**:
    *   A high-performance, ultra-lightweight Prometheus alternative.
    *   Scrapes the proxy every 10 seconds to store historical data.
3.  **Grafana**:
    *   Visualizes the data.
    *   Pre-provisioned with VictoriaMetrics as the default data source.
    *   Pre-provisioned with an **Ollama Activity Timeline** dashboard.

## 🛠️ Optimization for Raspberry Pi 3B+ (1GB RAM)

This stack is aggressively tuned to ensure it never crashes a 1GB RAM device:

*   **Hard Memory Ceilings**: Docker Compose enforces strict limits (Proxy: 64MB, VictoriaMetrics: 128MB, Grafana: 150MB). Total footprint is locked to **< 350MB**.
*   **VictoriaMetrics Tuning**: Uses `-memory.allowedPercent=10` to minimize internal caching and RAM usage.
*   **Grafana Lean Mode**: Disabled Alerting, Reporting, and Unified Alerting background services to save ~20-30MB of RAM.
*   **Result**: The idle stack uses only **~137MB of RAM**, leaving plenty of room for your OS and Agent.

## 📂 Project Structure

```text
.
├── docker-compose.yml           # Optimized container orchestration
├── prometheus/
│   └── prometheus.yml           # Scrape configuration
├── proxy/
│   ├── main.py                  # Proxy logic & metric extraction
│   ├── requirements.txt         # Python dependencies
│   └── Dockerfile               # ARM-compatible build
├── grafana/
│   └── provisioning/            # Auto-setup for Data Sources & Dashboards
└── test_proxy.sh                # Test script to verify the stack
```

## 🏁 Getting Started

### 1. Configure the Target IP
Edit `docker-compose.yml` and update the `OLLAMA_HOST` to the IP of your Mac Studio:
```yaml
environment:
  - OLLAMA_HOST=http://10.0.0.172:11434
```

### 2. Deployment
On your Raspberry Pi (or local machine):
```bash
docker compose up -d --build
```

### 3. Point your Agent to the Proxy
Update your Agent's `api_base` to point to the Pi's IP (or `localhost`) on port `8000`:
*   **OpenAI SDK**: `api_base="http://<PI_IP>:8000/v1"`
*   **Ollama SDK**: `host="http://<PI_IP>:8000"`

### 4. Visualize
Open **`http://<PI_IP>:3000`** (Login: `admin` / `admin`).
Open the **"Ollama Activity Timeline"** dashboard to see your token generation history.

## 🧪 Testing
Run the provided test script to generate some sample metrics:
```bash
./test_proxy.sh
```
Then check **`http://localhost:8000/metrics`** to see the counters increase.
