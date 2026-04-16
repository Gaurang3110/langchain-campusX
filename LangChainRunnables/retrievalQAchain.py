from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS


load_dotenv()

#Load the doc
loader = TextLoader("docs.txt")
documents = loader.load()

#Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
docs = text_splitter.split_documents(documents)

#Convert into embeddings and store in FAISS
vectorstore = FAISS.from_documents(docs,HuggingFaceEmbeddings())

#Create a retriever
retriever = vectorstore.as_retriever()

#Initiate the LLM
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

# Define the model
model = ChatHuggingFace(llm=llm)

#Create RetrievalQAChain
qa_chain = RetrievalQA.from_chain_type(llm = model , retriever = retriever)

#Manually retrieve the relevant document
query = "What are the key takeways from document?"
# retrieved_documents = retriever.get_relevant_documents(query)
answer = qa_chain.run(query)

# #Manually pass retrieved textx to llm
# prompt = f"Baed on the following text,ans the questions: {query}\n\n{retrieved_text}"
# answer = model.predict(prompt)

#Print the answer
print("Answer:",answer)
