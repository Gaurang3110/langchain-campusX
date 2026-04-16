# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate
# from langchain.document_loaders import TextLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import FAISS
#
#
# load_dotenv()
#
# #Load the doc
# loader = TextLoader("docs.txt")
# documents = loader.load()
#
# #Split the text into smaller chunks
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
# docs = text_splitter.split_documents(documents)
#
# #Convert into embeddings and store in FAISS
# vectorstore = FAISS.from_documents(docs,HuggingFaceEmbeddings())
#
# #Create a retriever
# retriever = vectorstore.as_retriever()
#
# #Manually retrieve the relevant document
# query = "What are the key takewats from document?"
# retrieved_documents = retriever.get_relevant_documents(query)
#
# #Combine retrieved text into single prompt
# retrieved_text = "\n".join([doc.page_content for doc in retrieved_documents])
#
# #Initiate the LLM
# llm = HuggingFaceEndpoint(
#     repo_id="google/gemma-2-2b-it",
#     task="text-generation"
# )
#
# # Define the model
# model = ChatHuggingFace(llm=llm)
#
# #Manually pass retrieved textx to llm
# prompt = f"Baed on the following text,ans the questions: {query}\n\n{retrieved_text}"
# answer = model.predict(prompt)
#
# #Print the answer
# print("Answer:",answer)
#

from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

load_dotenv()

# Load the document
loader = TextLoader("docs.txt")
documents = loader.load()

# Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Create embeddings and store them in FAISS
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
vectorstore = FAISS.from_documents(docs, embedding)

# Create a retriever
retriever = vectorstore.as_retriever()

# Retrieve relevant documents
query = "What are the key takeaways from the document?"
retrieved_documents = retriever.get_relevant_documents(query)
retrieved_text = "\n".join([doc.page_content for doc in retrieved_documents])

# Use HuggingFaceEndpoint directly
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation",  # text-generation, not text2text-generation
    max_new_tokens=500,
    temperature=0.7,
    do_sample=True,
    model_kwargs={"use_cache": True}
)

# Create the prompt for the text-generation model
final_prompt = f"Based on the following text, answer the question:\n\n{retrieved_text}\n\nQuestion: {query}\nAnswer:"

# Get response
response = llm.invoke(final_prompt)

print("Answer:", response)
