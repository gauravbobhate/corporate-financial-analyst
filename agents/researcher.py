from database.vector_store import get_vector_store
from utils.config_loader import load_config

# Load configurations
CONFIG = load_config()

def get_relevant_context(query: str, k: int = 4) -> str:
    """
    Searches the ChromaDB vector store for chunks matching the query.
    
    Args:
        query: The user's question (e.g., "What is the total revenue?")
        k: The number of chunks to retrieve.
        
    Returns:
        A formatted string containing the combined text of the best chunks,
        along with where they came from.
    """
    print(f"🔍 Researcher is searching database for: '{query}'")
    
    try:
        # Connect to our existing database
        db = get_vector_store()
        
        # Turn the database into a "Retriever"
        retriever = db.as_retriever(search_kwargs={"k": k})
        
        # Perform the actual vector similarity search
        docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant financial information found in the database."

        # Format the retrieved chunks into a single readable string for the LLM
        context_string = ""
        for i, doc in enumerate(docs, 1):
            # Extract metadata (where did this come from?)
            # Unstructured automatically adds 'source' to the metadata
            source_file = doc.metadata.get('source', 'Unknown Document')
            # Clean up the path to just show the filename
            clean_source = source_file.split('\\')[-1].split('/')[-1]

            # Extract the page number (Unstructured saves this automatically)
            page_num = doc.metadata.get('page_number', 'Unknown Page')
            
            context_string += f"--- Excerpt {i} (Source: {clean_source}, Page: {page_num}) ---\n"
            context_string += f"{doc.page_content}\n\n"
            
        print(f"✅ Researcher found {len(docs)} relevant excerpts.")
        return context_string
        
    except Exception as e:
        print(f"❌ Database search failed: {e}")
        return "Error: Could not retrieve information from the database."

# Quick test if you run this file directly
if __name__ == "__main__":
    test_query = "What are the primary risk factors?"
    result = get_relevant_context(test_query)
    print("\n=== SEARCH RESULTS ===")
    print(result)