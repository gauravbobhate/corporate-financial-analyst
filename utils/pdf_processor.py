import os
from typing import List
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def process_pdf(file_path: str, strategy: str = "hi_res", chunk_size: int = 1000, chunk_overlap: int = 150) -> List[Document]:
    """
    Parses a PDF using OCR and splits it into semantic chunks.
    
    Args:
        file_path: Path to the 10-K PDF.
        strategy: 'hi_res' (best for tables/OCR) or 'fast'.
        chunk_size: Target characters per chunk.
        chunk_overlap: Shared characters between adjacent chunks.
        
    Returns:
        List of Document objects ready for embedding.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    print(f"--- Extracting text from {os.path.basename(file_path)} using {strategy} strategy ---")
    
    # 1. Load the PDF. 'hi_res' is essential for 10-Ks because it uses layout analysis to find tables
    loader = UnstructuredPDFLoader(
        file_path, 
        strategy=strategy,
        mode="paged",
        infer_table_structure=True,  # Attempts to keep table data together
        chunking_strategy="basic"    # Unstructured's internal chunking
    )
    
    docs = loader.load()

    # 2. Refine Chunking. Even though Unstructured chunks, LangChain's Recursive splitter is better at ensuring we don't cut off words mid-sentence.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True, # Useful for referencing where in the PDF the text came from
    )
    
    final_chunks = text_splitter.split_documents(docs)
    print(f"Successfully created {len(final_chunks)} chunks.")
    
    return final_chunks