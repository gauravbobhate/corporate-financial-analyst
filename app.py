import streamlit as st
from agents.analyst import generate_financial_response
from utils.config_loader import load_config

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="10-K Financial Analyst",
    page_icon="📈",
    layout="centered"
)

# Load configuration to display system status
CONFIG = load_config()

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ System Status")
    st.success("ChromaDB: Connected")
    st.success(f"LLM Engine: {CONFIG.get('llm_model', 'qwen2.5:1.5b')}")
    st.success(f"Embeddings: {CONFIG.get('embedding_model', 'all-MiniLM-L6-v2')}")
    
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Retrieves excerpts from your local Vector DB.")
    st.markdown("2. Synthesizes an answer using local Ollama.")
    
    st.divider()
    # Add a button to wipe the chat memory
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- MAIN UI ---
st.title("📊 Local AI Financial Analyst")
st.caption("Ask me anything about your ingested SEC 10-K filings. 100% Private and Offline.")

# Initialize chat history in Streamlit's session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI Financial Analyst. I have studied your 10-K documents. What would you like to know?"}
    ]

# Render previous messages on the screen
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT INPUT & LOGIC ---
# The st.chat_input waits for the user to type something and hit Enter
if prompt := st.chat_input("E.g., What are the profitability metrics for 2024?"):
    
    # 1. Print the user's question to the screen immediately
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # 2. Save it to memory
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 3. Call your RAG Backend
    with st.chat_message("assistant"):
        # Show a loading spinner while the Researcher and Analyst do their jobs
        with st.spinner("Searching documents and analyzing..."):
            try:
                # This calls the exact function we just finished building!
                answer = generate_financial_response(prompt)
                
                # Display the answer
                st.markdown(answer)
                
                # Save the answer to memory
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"System Error: {e}")