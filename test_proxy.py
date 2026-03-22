import urllib.request
import json
import time
import sys

URL = "http://localhost:8000/v1/chat/completions"
HEADERS = {"Content-Type": "application/json"}
DATA = {
    "model": "qwen3-5-9b-uncensored:latest",
    "messages": [
        {
            "role": "user",
            "content": "Why is the sky blue? Answer in one short sentence."
        }
    ]
}

def run_test():
    print(f"Sending test request to {URL}...")
    print(f"Model: {DATA['model']}")
    print("-" * 40)
    
    req = urllib.request.Request(
        URL, 
        data=json.dumps(DATA).encode('utf-8'), 
        headers=HEADERS, 
        method='POST'
    )
    
    start_time = time.time()
    
    try:
        with urllib.request.urlopen(req) as response:
            result = response.read().decode('utf-8')
            duration = time.time() - start_time
            
            print(f"✅ Success! Received response in {duration:.2f} seconds.\n")
            
            # Since the proxy streams by default, the result might be line-delimited JSON
            print("Response Data:")
            try:
                # Try to parse as single JSON object first
                parsed_json = json.loads(result)
                print(json.dumps(parsed_json, indent=2))
            except json.JSONDecodeError:
                # If it fails, it's likely a stream. Just print the raw text.
                print(result)
                
            print("-" * 40)
            print("\nNext step: Check http://localhost:8000/metrics to see your token counts increase!")
            
    except urllib.error.URLError as e:
        print(f"❌ Error: Could not connect to the proxy at {URL}")
        print(f"Details: {e.reason}")
        print("Make sure your docker containers are running (`docker compose up -d`)")
        sys.exit(1)
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_test()
