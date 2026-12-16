def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn
warnings.filterwarnings('ignore')
import os
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
os.environ.setdefault('USER_AGENT', 'langchain-course-script/1.0')
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from dotenv import find_dotenv, load_dotenv
from langchain_ibm import ChatWatsonx
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv(find_dotenv())
api_key = os.getenv("WATSONX_APIKEY")
project_id = os.getenv("WATSONX_PROJECT_ID")
url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

missing = [name for name, value in {"WATSONX_APIKEY": api_key, "WATSONX_PROJECT_ID": project_id}.items() if not value]
if missing:
    raise SystemExit(f"Missing in the repo-root .env file: {', '.join(missing)}")

credentials = {
    "url": url,
    "api_key": api_key
}

model_id = 'ibm/granite-4-h-small' 

parameters = {
    GenParams.MAX_NEW_TOKENS: 256,  # this controls the maximum number of tokens in the generated output
    GenParams.TEMPERATURE: 0.2, # this randomness or creativity of the model's responses 
}
model = ModelInference(
    model_id=model_id,
    params=parameters,
    credentials=credentials,
    project_id=project_id
)

llama_llm = WatsonxLLM(model = model)
chat_llm = ChatWatsonx(
    model_id=model_id,
    url=credentials["url"],
    project_id=project_id,
    params=parameters,
)

# Exercise 5
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory, ChatMessageHistory
from langchain.chains import ConversationChain

# 1. The language model: chat_llm from the setup above

# 2. Create a simple conversation with chat history
history = ChatMessageHistory()

# Add some initial messages (optional)
history.add_user_message("Hello, my name is Alice.")
history.add_ai_message("Hello, Alice")

# 3. Print the current conversation history
print(history.messages)

# 4. Set up a conversation chain with memory
conversation = ConversationChain(
    llm=chat_llm,
    verbose=True,
    # Pass the history in, so the chain knows the user's name is Alice
    memory=ConversationBufferMemory(chat_memory=history)
)


# 5. Function to simulate a conversation
def chat_simulation(conversation, inputs):
    """Run a series of inputs through the conversation chain and display responses"""
    print("\n=== Beginning Chat Simulation ===")
    
    for i, user_input in enumerate(inputs):
        print(f"\n--- Turn {i+1} ---")
        print(f"Human: {user_input}")
        
        # Get response from the conversation chain
        response = conversation.invoke(input=user_input)
        
        # Print the AI's response
        print(f"AI: {response['response']}")
    
    print("\n=== End of Chat Simulation ===")

# 6. Test with a series of related questions
test_inputs = [
    "My favorite color is blue.",
    "I enjoy hiking in the mountains.",
    "What activities would you recommend for me?",
    "What was my favorite color again?",
    "Can you remember both my name and my favorite color?"
]

chat_simulation(conversation, test_inputs)

# 7. Examine the conversation memory
print("\nFinal Memory Contents:")
print(conversation.memory.buffer)

# 8. Create a summarizing memory that will compress the conversation.
# langchain_ibm 0.1.12 has no chat template for Granite 4: it sends the whole
# summary prompt as "Human: ...\nAI:". With the default summary prompt the model
# then just continues the transcript instead of summarizing it. Fencing the
# transcript and ending with an instruction fixes that.
from langchain_core.prompts import PromptTemplate

summary_prompt = PromptTemplate.from_template('''Update the running summary of a conversation between a user and an assistant.

Previous summary:
"""
{summary}
"""

New conversation lines:
"""
{new_lines}
"""

Write the updated summary in at most 4 sentences, in the third person.
Start from the previous summary and add the new lines to it: never drop a
personal fact the user shared (name, favorite color, hobbies).
Output only the summary, do not reply to the user.''')
summary_memory = ConversationSummaryMemory(llm=chat_llm, prompt=summary_prompt)
# Save the initial context to the summary memory
summary_memory.save_context(
    {"input": "Hello, my name is Alice."}, 
    {"output": "Hello Alice! It's nice to meet you. How can I help you today?"}
)
summary_conversation = ConversationChain(
   llm=chat_llm,
   memory=summary_memory,
   verbose=True
)

print("\n\n=== Testing Conversation Summary Memory ===")
# Let's use the same inputs for comparison
chat_simulation(summary_conversation, test_inputs)

print("\nFinal Summary Memory Contents:")
print(summary_memory.buffer)

# 9. Compare the two memory types
print("\n=== Memory Comparison ===")
print(f"Buffer Memory Size: {len(conversation.memory.buffer)} characters")
print(f"Summary Memory Size: {len(summary_memory.buffer)} characters")
print("\nThe conversation summary memory typically creates a more compact representation of the chat history.")
