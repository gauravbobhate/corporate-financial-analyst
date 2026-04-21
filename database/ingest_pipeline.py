import os
import glob
import time
import shutil
from utils.pdf_processor import process_pdf
from database.vector_store import add_to_database
from utils.config_loader import load_config

# Disable ChromaDB telemetry to stop the annoying capture() warnings
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Load configurations
CONFIG = load_config()
RAW_DATA_DIR = "./data/raw"
PROCESSED_DATA_DIR = "./data/raw/Processed"


def format_time(seconds: float) -> str:
    """Helper to format seconds into mm:ss"""
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs}s"

def run_pipeline():
    """
    Orchestrates the ingestion of all PDFs in the raw data directory.
    Finds PDFs, extracts chunks via OCR, and saves them to the Vector DB.
    """
    print("=== Starting 10-K Ingestion Pipeline ===")
    pipeline_start = time.time()

    # Ensure the raw directory exists
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Find all PDFs in the raw directory & ignore the processed folder
    pdf_files = [f for f in glob.glob(os.path.join(RAW_DATA_DIR, "*.pdf")) if os.path.isfile(f)]
    
    if not pdf_files:
        print(f"❌ No PDF files found in {RAW_DATA_DIR}.")
        print("Please place your downloaded 10-K PDFs in that folder.")
        return

    for file_path in pdf_files:
        print(f"\nProcessing: {os.path.basename(file_path)}")
        file_start = time.time()
        try:
            # Phase 1: Map (Extract and Chunk)
            chunks = process_pdf(
                file_path=file_path,
                strategy=CONFIG.get("ocr_strategy", "hi_res"),
                chunk_size=CONFIG.get("chunk_size", 1000),
                chunk_overlap=CONFIG.get("chunk_overlap", 150)
            )
            
            # Phase 2: Store (Embed and Save to ChromaDB)
            add_to_database(chunks)
            destination_path = os.path.join(PROCESSED_DATA_DIR, os.path.basename(file_path))
            # If a file with the same name exists in Processed, replace it
            if os.path.exists(destination_path):
                os.remove(destination_path)
                
            shutil.move(file_path, destination_path)

            file_duration = time.time() - file_start
            print(f"✅ Successfully processed and archived {os.path.basename(file_path)} in {format_time(file_duration)}")
            
        except Exception as e:
            print(f"❌ Failed to process {os.path.basename(file_path)}. Error: {e}")
            print("File left in raw folder for inspection.")

    pipeline_duration = time.time() - pipeline_start
    print(f"\n=== Pipeline Complete in {format_time(pipeline_duration)} ===")

if __name__ == "__main__":
    run_pipeline()