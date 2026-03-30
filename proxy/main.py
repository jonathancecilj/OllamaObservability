import os
import json
import logging
import asyncio
import time
from typing import Optional, Dict, Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import make_asgi_app, Counter, Histogram
import httpx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ollama-proxy")

app = FastAPI(title="PicoClaw Ollama Observability Proxy")

# Persistence Configuration
STATE_FILE = os.getenv("STATE_FILE", "/app/data/proxy_state.json")

def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load state: {e}")
    return {"prompt_tokens": {}, "eval_tokens": {}, "errors": {}}

def save_state(state: Dict[str, Any]):
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(state, f)
    except Exception as e:
        logger.error(f"Failed to save state: {e}")

# Initial state load
initial_state = load_state()

# Prometheus Metrics
PROMPT_TOKENS = Counter(
    "ollama_prompt_eval_count_total",
    "Total number of tokens evaluated in prompts",
    ["model"]
)
EVAL_TOKENS = Counter(
    "ollama_eval_count_total",
    "Total number of tokens generated",
    ["model"]
)
TOTAL_DURATION = Histogram(
    "ollama_total_duration_seconds",
    "Total time spent processing the request",
    ["model"]
)
EVAL_DURATION = Histogram(
    "ollama_eval_duration_seconds",
    "Time spent generating the response",
    ["model"]
)
REQUEST_ERRORS = Counter(
    "ollama_request_errors_total",
    "Total number of failed requests to Ollama",
    ["model", "error_type"]
)

# Populate initial state into Prometheus counters
for model, val in initial_state["prompt_tokens"].items():
    PROMPT_TOKENS.labels(model=model).inc(val)
for model, val in initial_state["eval_tokens"].items():
    EVAL_TOKENS.labels(model=model).inc(val)
for key, val in initial_state["errors"].items():
    # Key is "model|error_type"
    try:
        m, et = key.split("|")
        REQUEST_ERRORS.labels(model=m, error_type=et).inc(val)
    except: pass

# Add prometheus asgi middleware to route /metrics, not a separate port
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://10.0.0.172:11434")

# Extreme timeout configuration for very large models (e.g. 23GB+)
TIMEOUT_CONFIG = httpx.Timeout(None, connect=900.0)
client = httpx.AsyncClient(timeout=TIMEOUT_CONFIG)

@app.on_event("shutdown")
async def shutdown_event():
    await client.aclose()

def process_metrics(data: Dict[str, Any], model: str, manual_duration: Optional[float] = None):
    """Extract metrics from Ollama JSON payload and record them."""
    try:
        state = load_state()
        
        # Native Ollama metrics
        p_inc = data.get("prompt_eval_count", 0)
        e_inc = data.get("eval_count", 0)
        
        # OpenAI Compatibility metrics
        if "usage" in data and data["usage"]:
            usage = data["usage"]
            p_inc += usage.get("prompt_tokens", 0)
            e_inc += usage.get("completion_tokens", 0)

        if p_inc > 0:
            PROMPT_TOKENS.labels(model=model).inc(p_inc)
            state["prompt_tokens"][model] = state["prompt_tokens"].get(model, 0) + p_inc
            
        if e_inc > 0:
            EVAL_TOKENS.labels(model=model).inc(e_inc)
            state["eval_tokens"][model] = state["eval_tokens"].get(model, 0) + e_inc
            
        # Histograms aren't persisted (too complex and resets are fine)
        if "total_duration" in data:
            TOTAL_DURATION.labels(model=model).observe(data["total_duration"] / 1e9)
        elif manual_duration is not None:
            TOTAL_DURATION.labels(model=model).observe(manual_duration)
            
        if "eval_duration" in data:
            EVAL_DURATION.labels(model=model).observe(data["eval_duration"] / 1e9)
            
        save_state(state)
        logger.info(f"Recorded metrics for {model}")
    except Exception as e:
        logger.error(f"Error processing metrics: {e}")

def record_error(model: str, error_type: str):
    try:
        REQUEST_ERRORS.labels(model=model, error_type=error_type).inc()
        state = load_state()
        key = f"{model}|{error_type}"
        state["errors"][key] = state["errors"].get(key, 0) + 1
        save_state(state)
    except Exception as e:
        logger.error(f"Error recording error metric: {e}")

async def stream_and_intercept(response: httpx.Response, model: str, start_time: float):
    """Streams the response from Ollama while intercepting the final metrics chunk."""
    try:
        async for chunk in response.aiter_lines():
            if not chunk: continue
            yield chunk + "\n"
            try:
                if chunk.startswith("data: "):
                    data_str = chunk[6:]
                    if data_str.strip() == "[DONE]": continue
                    data = json.loads(data_str)
                else:
                    data = json.loads(chunk)
                if data.get("done") is True or data.get("usage"):
                    duration = time.time() - start_time
                    process_metrics(data, model, manual_duration=duration)
            except json.JSONDecodeError: pass
    except Exception as e:
        logger.error(f"Streaming error for model {model}: {type(e).__name__} - {e}")
        record_error(model, f"stream_{type(e).__name__}")
        raise

@app.post("/api/generate")
@app.post("/api/chat")
@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def proxy_ollama(request: Request):
    path = request.url.path
    target_url = f"{OLLAMA_HOST}{path}"
    body = await request.body()
    try:
        body_json = json.loads(body)
        model_name = body_json.get("model", "unknown")
        is_stream = body_json.get("stream", False) if path.startswith("/v1") else body_json.get("stream", True)
    except json.JSONDecodeError:
        model_name = "unknown"
        is_stream = True

    req = client.build_request(
        method="POST",
        url=target_url,
        content=body,
        headers={k: v for k, v in request.headers.items() if k.lower() != "host"}
    )
    start_time = time.time()
    try:
        ollama_response = await client.send(req, stream=True)
        if ollama_response.status_code >= 400:
            logger.warning(f"Ollama returned {ollama_response.status_code} for {model_name}")
            record_error(model_name, f"http_{ollama_response.status_code}")
    except httpx.TimeoutException as exc:
        logger.error(f"Timeout communicating with Ollama for {model_name}: {type(exc).__name__}")
        record_error(model_name, "timeout")
        return Response(status_code=504, content=f"Gateway Timeout: Ollama took too long to respond while loading model {model_name}")
    except httpx.RequestError as exc:
        logger.error(f"Connection error communicating with Ollama for {model_name}: {type(exc).__name__} - {exc}")
        record_error(model_name, "connection_error")
        return Response(status_code=502, content=f"Bad Gateway: Could not reach Ollama server for model {model_name}")

    if is_stream:
        return StreamingResponse(
            stream_and_intercept(ollama_response, model_name, start_time),
            status_code=ollama_response.status_code,
            media_type="text/event-stream" if path.startswith("/v1") else "application/x-ndjson"
        )
    else:
        try:
            content = await ollama_response.aread()
            data = json.loads(content)
            duration = time.time() - start_time
            if data.get("done") is True or "total_duration" in data or "usage" in data:
                process_metrics(data, model_name, manual_duration=duration)
            return Response(
                content=content,
                status_code=ollama_response.status_code,
                headers={k: v for k, v in ollama_response.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")}
            )
        except Exception as e:
            logger.error(f"Response processing error for {model_name}: {type(e).__name__} - {e}")
            record_error(model_name, "processing_error")
            return Response(status_code=500, content="Internal Server Error: Could not process Ollama response")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
