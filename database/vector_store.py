import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Import the config loader we built earlier
from utils.config_loader import load_config

# 1. Load Configurations
CONFIG = load_config()
EMBEDDING_MODEL = CONFIG.get("embedding_model", "all-MiniLM-L6-v2")
# Hardcoded to match the project structure we agreed upon
PERSIST_DIRECTORY = "./data/chroma_db"

def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Initializes the local HuggingFace embedding model.
    Downloads it to cache on the first run.
    """
    print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def get_vector_store() -> Chroma:
    """
    Connects to the local ChromaDB instance. 
    Creates the directory if it doesn't exist.
    """
    embeddings = get_embedding_function()
    
    # Ensure the target directory exists before initializing Chroma
    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
    
    # Initialize the database client
    db = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    return db

def add_to_database(chunks: List[Document]):
    """
    Takes processed chunks, embeds them, and saves them to disk.
    """
    if not chunks:
        print("Warning: No chunks provided to save.")
        return

    print(f"--- Preparing to save {len(chunks)} chunks to ChromaDB ---")
    db = get_vector_store()
    
    # LangChain's Chroma wrapper handles the embedding and saving automatically
    db.add_documents(documents=chunks)
    print(f"✅ Successfully saved {len(chunks)} chunks to {PERSIST_DIRECTORY}")