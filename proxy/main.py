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

# Add prometheus asgi middleware to route /metrics, not a separate port
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://10.0.0.172:11434") # Default to a local IP, configurable via env

# Setup HTTP Client
client = httpx.AsyncClient(timeout=300.0) # Long timeout for inference

@app.on_event("shutdown")
async def shutdown_event():
    await client.aclose()

def process_metrics(data: Dict[str, Any], model: str, manual_duration: Optional[float] = None):
    """Extract metrics from Ollama JSON payload and record them."""
    try:
        # Native Ollama metrics
        if "prompt_eval_count" in data:
            PROMPT_TOKENS.labels(model=model).inc(data["prompt_eval_count"])
            
        if "eval_count" in data:
            EVAL_TOKENS.labels(model=model).inc(data["eval_count"])
            
        # Ollama returns duration in nanoseconds. Convert to seconds.
        if "total_duration" in data:
            TOTAL_DURATION.labels(model=model).observe(data["total_duration"] / 1e9)
        elif manual_duration is not None:
            TOTAL_DURATION.labels(model=model).observe(manual_duration)
            
        if "eval_duration" in data:
            EVAL_DURATION.labels(model=model).observe(data["eval_duration"] / 1e9)
            
        # OpenAI Compatibility metrics
        if "usage" in data and data["usage"]:
            usage = data["usage"]
            if "prompt_tokens" in usage:
                PROMPT_TOKENS.labels(model=model).inc(usage["prompt_tokens"])
            if "completion_tokens" in usage:
                EVAL_TOKENS.labels(model=model).inc(usage["completion_tokens"])

        logger.info(f"Recorded metrics for {model}")
    except Exception as e:
        logger.error(f"Error processing metrics: {e}")

async def stream_and_intercept(response: httpx.Response, model: str, start_time: float):
    """Streams the response from Ollama while intercepting the final metrics chunk."""
    async for chunk in response.aiter_lines():
        if not chunk:
            continue
        
        # Yield the chunk back to the client immediately
        yield chunk + "\n"
        
        try:
            # Check for OpenAI SSE format "data: {...}"
            if chunk.startswith("data: "):
                data_str = chunk[6:]
                if data_str.strip() == "[DONE]":
                    continue
                data = json.loads(data_str)
            else:
                data = json.loads(chunk)
            
            # The final chunk in Ollama streams contains the 'done' flag or 'usage' info
            if data.get("done") is True or data.get("usage"):
                duration = time.time() - start_time
                process_metrics(data, model, manual_duration=duration)
        except json.JSONDecodeError:
            pass

@app.post("/api/generate")
@app.post("/api/chat")
@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def proxy_ollama(request: Request):
    path = request.url.path
    target_url = f"{OLLAMA_HOST}{path}"
    
    # Read request body to get the model name
    body = await request.body()
    try:
        body_json = json.loads(body)
        model_name = body_json.get("model", "unknown")
        # Ensure streaming is requested if it's not explicitly false
        is_stream = body_json.get("stream", False) if path.startswith("/v1") else body_json.get("stream", True)
    except json.JSONDecodeError:
        model_name = "unknown"
        is_stream = True

    # Forward the request
    req = client.build_request(
        method="POST",
        url=target_url,
        content=body,
        headers={k: v for k, v in request.headers.items() if k.lower() != "host"}
    )
    
    start_time = time.time()
    
    try:
        ollama_response = await client.send(req, stream=True)
    except httpx.RequestError as exc:
        logger.error(f"Error communicating with Ollama: {exc}")
        return Response(status_code=502, content="Bad Gateway: Could not reach Ollama server")

    if is_stream:
        # Stream the response and intercept the final metrics chunk
        return StreamingResponse(
            stream_and_intercept(ollama_response, model_name, start_time),
            status_code=ollama_response.status_code,
            media_type="text/event-stream" if path.startswith("/v1") else "application/x-ndjson"
        )
    else:
        # Non-streaming: Read the whole response, process, and return
        content = await ollama_response.aread()
        try:
            data = json.loads(content)
            duration = time.time() - start_time
            if data.get("done") is True or "total_duration" in data or "usage" in data:
                process_metrics(data, model_name, manual_duration=duration)
        except json.JSONDecodeError:
            pass
            
        return Response(
            content=content,
            status_code=ollama_response.status_code,
            headers={k: v for k, v in ollama_response.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
