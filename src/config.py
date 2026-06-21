from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

BASE_DIR = Path(__file__).resolve().parent

DATA_FOLDER = str(BASE_DIR.parent / "data")
DB_FOLDER = str(BASE_DIR / "db")

COLLECTION_NAME = "document_knowledge_base"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200