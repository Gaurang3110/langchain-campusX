from dotenv import load_dotenv
import os
from langchain_openai import OpenAI

# Load the .env file
load_dotenv()

# You don't need to explicitly use os.getenv if using LangChain/OpenAI defaults
llm = OpenAI(model="gpt-3.5-turbo-instruct")

result = llm.invoke("What is the capital of India?")
print(result)
