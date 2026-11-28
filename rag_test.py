from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

# Connect to the local embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Connect to the existing ChromaDB
vectorstore = Chroma(
    collection_name="tbic_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Connect to local Llama 3.1
llm = OllamaLLM(
    model="llama3.1:8b"
)

# User request
question = "Create a short website introduction about The Brain Injury Community using only the information provided."

print("\nSearching TBIC knowledge base...\n")

# Retrieve relevant TBIC information
results = vectorstore.similarity_search(
    question,
    k=3
)

# Combine retrieved information
context = "\n\n".join(
    document.page_content for document in results
)

print("--- Retrieved TBIC Information ---\n")
print(context)

print("\n--- Llama 3.1 Generated Draft ---\n")

# Create prompt using retrieved information
prompt = f"""
You are assisting The Brain Injury Community Inc.

Use ONLY the information provided in the context below.

Do not invent facts or add information that is not contained in the context.

Context:
{context}

Task:
{question}

Write a clear and accessible short website introduction.
"""

# Generate response using Llama 3.1
response = llm.invoke(prompt)

print(response)