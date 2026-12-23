
from dotenv import find_dotenv, load_dotenv
import os
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_ibm import WatsonxLLM

load_dotenv(find_dotenv())
api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("WATSONX_PROJECT_ID")
url = os.getenv("WATSONX_URL")

def create_watsonx_llm(model_id, params = []):
    if (len(params) == 0):
        params = {
            GenParams.MIN_NEW_TOKENS: 130,
            GenParams.MAX_NEW_TOKENS: 256,
            GenParams.TEMPERATURE: 0.5
        }

    credentials = {
        "url": url,
        "api_key": api_key
    }


    model = ModelInference(
        model_id=model_id,
        params=params,
        credentials=credentials,
        project_id=project_id
    )

    return WatsonxLLM(watsonx_model=model)