from dotenv import find_dotenv, load_dotenv
import os
import requests

load_dotenv(find_dotenv())
url = os.getenv("LOCAL_URL")

params = {
    "temperature": 0,
    "num_predict": 100,
}

model_id = "hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL"

text = """
Only reply with the answer. What is the capital of Canada?
"""

response = requests.post(
    f"{url}/api/generate",
    json={
        "model": model_id,
        "prompt": text,
        "options": params,
        "think": False,
        "stream": False,
    },
    timeout=120,
)
response.raise_for_status()

print(response.json()["response"])
