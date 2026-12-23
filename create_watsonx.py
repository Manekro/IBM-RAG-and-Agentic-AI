from dotenv import find_dotenv, load_dotenv
import os
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.metanames import EmbedTextParamsMetaNames
from langchain_ibm import WatsonxLLM, WatsonxEmbeddings

load_dotenv(find_dotenv())
api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("WATSONX_PROJECT_ID")
url = os.getenv("WATSONX_URL")
credentials = {
    "url": url,
    "api_key": api_key
}

DEFAULT_LLM_MODEL_ID = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8"
DEFAULT_EMBEDDING_MODEL_ID = "ibm/granite-embedding-278m-multilingual"


def create_watsonx_llm(model_id=DEFAULT_LLM_MODEL_ID, params=None):
    if not params:
        params = {
            GenParams.MIN_NEW_TOKENS: 130,
            GenParams.MAX_NEW_TOKENS: 256,
            GenParams.TEMPERATURE: 0.5
        }

    model = ModelInference(
        model_id=model_id,
        params=params,
        credentials=credentials,
        project_id=project_id
    )

    return WatsonxLLM(watsonx_model=model)


def create_watsonx_embedding(model_id=DEFAULT_EMBEDDING_MODEL_ID, embed_params=None):
    if not embed_params:
        embed_params = {
            # Max input length of the embedding model; longer chunks are cut off.
            EmbedTextParamsMetaNames.TRUNCATE_INPUT_TOKENS: 512,
            EmbedTextParamsMetaNames.RETURN_OPTIONS: {"input_text": True},
        }

    return WatsonxEmbeddings(
        model_id=model_id,
        params=embed_params,
        url=url,
        apikey=api_key,
        project_id=project_id
    )
