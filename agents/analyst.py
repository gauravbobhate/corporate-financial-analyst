from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from agents.researcher import get_relevant_context
from utils.config_loader import load_config
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Load configurations
CONFIG = load_config()
LLM_MODEL = CONFIG.get("llm_model", "qwen2.5:1.5b")

def get_llm():
    """Initializes the connection to the local Ollama instance."""
    print(f"Loading local LLM: {LLM_MODEL}...")
    # Fetch parameters with safe fallbacks
    model_name = CONFIG.get("llm_model", "qwen2.5:1.5b")
    temp = CONFIG.get("llm_temperature", 0.1)
    top_p = CONFIG.get("llm_top_p", 0.9)
    num_ctx = CONFIG.get("llm_context_window", 4096)
    num_predict = CONFIG.get("llm_max_tokens", 1024)
    
    print(f"Loading local LLM: {model_name} (Temp: {temp}, Ctx: {num_ctx})...")
    
    # Initialize Ollama with the fetched parameters
    return OllamaLLM(
        model=model_name,
        base_url="http://127.0.0.1:11434",
        temperature=temp,
        top_p=top_p,
        num_ctx=num_ctx,           # Ollama's parameter for context window
        num_predict=num_predict    # Ollama's parameter for max output tokens
    )

def generate_financial_response(query: str) -> str:
    """
    The core RAG pipeline:
    1. Gets context from the Vector DB via the Researcher.
    2. Builds a strict prompt.
    3. Asks the local LLM to synthesize an answer.
    """
    # 1. Map: Retrieve the raw paragraphs from ChromaDB
    context = get_relevant_context(query)
    
    # --- ADD THIS TO VERIFY YOUR DATA ---
    print("\n" + "="*40)
    print("👀 WHAT THE LLM IS READING:")
    print("="*40)
    print(context)
    print("="*40 + "\n")
    
    # 2. Define the System Rules
    if "No relevant financial information found" in context:
        template = """You are a helpful financial assistant. The user asked a question, but the exact data is not in the company's SEC filings.
        
        Answer the question using your general knowledge, but you MUST start your response with exactly:
        "Data not found in the SEC filings. However, based on my general training..."
        
        USER QUESTION: {question}
        ANSWER:"""
    else:
        # Give the LLM a strict, simple task when data IS found
        template = """You are a professional financial analyst. 
        
        CRITICAL RULE: Base your answer STRICTLY on the provided CONTEXT excerpts. Do not use outside knowledge. Cite the excerpt numbers.

        =========================
        CONTEXT:
        {context}
        =========================

        USER QUESTION: {question}
        FINANCIAL ANALYSIS:"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    # 3. Reduce: Send the combined prompt to Qwen 2.5
    print("\n🧠 Analyst is synthesizing the final response. Please wait...")
    llm = get_llm()
    
    # Chain the prompt and the LLM together
    chain = prompt | llm
    
    # Execute the chain
    response = chain.invoke({
        "context": context,
        "question": query
    })
    
    return response

# Quick test if you run this file directly
if __name__ == "__main__":
    test_query = "for which company and which years is financial info available in your database?"
    final_answer = generate_financial_response(test_query)
    
    print("\n" + "="*50)
    print("🤖 FINAL ANSWER:")
    print("="*50)
    print(final_answer)
    print("="*50)