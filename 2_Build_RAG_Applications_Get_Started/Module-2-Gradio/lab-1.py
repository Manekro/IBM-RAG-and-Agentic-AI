import gradio as gr
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_ibm import WatsonxLLM
from create_watsonx_llm import create_watsonx_llm

llm = create_watsonx_llm(model_id = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8")

# Function to generate a response from the model
def generate_response(prompt_txt):
    generated_response = llm.invoke(prompt_txt)
    return generated_response

# Create Gradio interface
chat_application = gr.Interface(
    fn=generate_response,
    inputs=gr.Textbox(label="Input", lines=2, placeholder="Type your question here..."),
    outputs=gr.Textbox(label="Output"),
    title="Watsonx.ai Chatbot",
    description="Ask any question and the chatbot will try to answer."
)

# Launch the app
chat_application.launch(server_name="127.0.0.1", server_port= 7860)