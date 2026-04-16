from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    input_variables=['topic'],
    template="Suggest a catchy blog title about {topic}"
)

chain = LLMChain(llm=model,prompt=prompt) #RunnableSequence

topic = input('Enter a topic')
output  = chain.run(topic)  #invoke

# formatted_prompt = prompt.format(topic=topic)
#
# blog_title = model.predict(formatted_prompt)

print("Generated Blog Title: {}",output)