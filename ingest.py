from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the TBIC document
with open("documents/TBIC_aboutus.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("TBIC document loaded successfully.")

# Split the document into smaller sections
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = text_splitter.create_documents([text])

print(f"Document split into {len(chunks)} chunks.")

# Create local embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Create local ChromaDB
vectorstore = Chroma(
    collection_name="tbic_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Store the document chunks
vectorstore.add_documents(chunks)

print("TBIC document successfully stored in ChromaDB.")