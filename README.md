# Local AI Financial Analyst (10-K RAG) 📈

A fully offline, privacy-focused Retrieval-Augmented Generation (RAG) application designed to analyze SEC 10-K financial filings. This project extracts data from dense financial PDFs and synthesizes answers using a local Large Language Model (LLM), ensuring zero data leaves your machine.

## Features
* **100% Local & Private:** No API keys required. All embeddings and LLM inference run locally on your hardware.
* **Intelligent PDF OCR:** Uses Unstructured to accurately extract and assemble text, including complex financial tables.
* **Interactive Web UI:** Built with Streamlit for a seamless, chat-like user experience.
* **Dynamic Configuration:** Easily swap out LLMs or adjust temperature/context windows via a centralized `config.json` file.

---

## ⚠️ Important Prerequisites

Before running this project, you must have the following installed on your machine:

1. **Python 3.9+**
2. **Ollama:** Installed and running in the background. Pull the default model via terminal:
   ```bash
   ollama pull qwen2.5:1.5b
   ```
3. **System Dependencies for Unstructured (OCR):**
   Because this app reads complex PDFs, it requires system-level libraries to process images and text:
   * **Tesseract OCR:** Must be installed and added to your system PATH.
   * **Poppler:** Must be installed and added to your system PATH.
   *(Note: If you are on Windows, you will need to download the Windows binaries for both of these tools).*

---

## Installation & Setup

**Step 1: Clone and install Python dependencies**
```bash
git clone https://github.com/YourUsername/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt
```

**Step 2: Add your PDF Data**
Create a folder named `data/raw` in the root directory. Place your downloaded SEC 10-K PDF files inside this folder.

**Step 3: Build the Database (Run this first!)**
The web app does not handle file uploads directly. You must run the ingestion script to process the PDFs, chunk the text, and save the vectors to ChromaDB.
```bash
python -m database.ingest_pipeline
```
*(Wait for the terminal to confirm that all chunks have been saved successfully).*

**Step 4: Launch the Web App**
Once the database is built, launch the Streamlit interface to chat with your financial data:
```bash
streamlit run app.py
```