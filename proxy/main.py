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
REQUEST_ERRORS = Counter(
    "ollama_request_errors_total",
    "Total number of failed requests to Ollama",
    ["model", "error_type"]
)

# Add prometheus asgi middleware to route /metrics, not a separate port
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://10.0.0.172:11434") # Default to a local IP, configurable via env

# Extreme timeout configuration for very large models (e.g. 23GB+)
# Connect: 900s (15 minutes - wait for Mac to load model from disk)
# Read/Write/Pool: None (Infinite - wait as long as needed for generation)
TIMEOUT_CONFIG = httpx.Timeout(None, connect=900.0)

# Setup HTTP Client
client = httpx.AsyncClient(timeout=TIMEOUT_CONFIG)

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
    try:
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
    except Exception as e:
        logger.error(f"Streaming error for model {model}: {type(e).__name__} - {e}")
        REQUEST_ERRORS.labels(model=model, error_type=f"stream_{type(e).__name__}").inc()
        raise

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
        # Check for non-200 status codes
        if ollama_response.status_code >= 400:
            logger.warning(f"Ollama returned {ollama_response.status_code} for {model_name}")
            REQUEST_ERRORS.labels(model=model_name, error_type=f"http_{ollama_response.status_code}").inc()
    except httpx.TimeoutException as exc:
        logger.error(f"Timeout communicating with Ollama for {model_name}: {type(exc).__name__}")
        REQUEST_ERRORS.labels(model=model_name, error_type="timeout").inc()
        return Response(status_code=504, content=f"Gateway Timeout: Ollama took too long to respond while loading model {model_name}")
    except httpx.RequestError as exc:
        logger.error(f"Connection error communicating with Ollama for {model_name}: {type(exc).__name__} - {exc}")
        REQUEST_ERRORS.labels(model=model_name, error_type="connection_error").inc()
        return Response(status_code=502, content=f"Bad Gateway: Could not reach Ollama server for model {model_name}")

    if is_stream:
        # Stream the response and intercept the final metrics chunk
        return StreamingResponse(
            stream_and_intercept(ollama_response, model_name, start_time),
            status_code=ollama_response.status_code,
            media_type="text/event-stream" if path.startswith("/v1") else "application/x-ndjson"
        )
    else:
        # Non-streaming: Read the whole response, process, and return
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
            REQUEST_ERRORS.labels(model=model_name, error_type="processing_error").inc()
            return Response(status_code=500, content="Internal Server Error: Could not process Ollama response")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
