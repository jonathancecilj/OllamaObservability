#!/bin/bash

echo "🚀 Sending test request to http://localhost:8000/v1/chat/completions..."
echo "Model: qwen3-5-9b-uncensored:latest"
echo "----------------------------------------"

# Record start time
START_TIME=$(date +%s)

# Run the curl command
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-5-9b-uncensored:latest",
    "messages": [
      {
        "role": "user",
        "content": "Why is the sky blue? Answer in one short sentence."
      }
    ]
  }'

# Calculate and print duration
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "----------------------------------------"
echo "✅ Request completed in ~${DURATION} seconds."
echo "Next step: Check http://localhost:8000/metrics to see your token counts increase!"
