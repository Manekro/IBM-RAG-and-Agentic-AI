from dotenv import find_dotenv, load_dotenv
import os
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai import Credentials

load_dotenv(find_dotenv())
api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("WATSONX_PROJECT_ID")
url = os.getenv("WATSONX_URL")

params = {
    GenTextParamsMetaNames.DECODING_METHOD: "greedy",
	GenTextParamsMetaNames.MAX_NEW_TOKENS: 100
}

credentials = {
    "url": url,
    "api_key": api_key
}

model_id = "hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL"

text = """
Only reply with the answer. What is the capital of Canada?
"""

model = ModelInference(
    model_id='mistralai/mistral-small-3-1-24b-instruct-2503',
    params=params,
    credentials=credentials,
    project_id=project_id
)

print(model.generate(text)['results'][0]['generated_text'])