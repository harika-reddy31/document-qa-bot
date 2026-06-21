import os
from pathlib import Path

from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    DB_FOLDER,
    COLLECTION_NAME
)

# Load embedding model once
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def extract_pdf(file_path):
    extracted_pages = []

    reader = PdfReader(file_path)

    for page_num, page in enumerate(reader.pages):

        text = page.extract_text()

        if text:
            extracted_pages.append(
                {
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "page": page_num + 1
                    }
                }
            )

    return extracted_pages


def chunk_documents(
        documents,
        chunk_size=1000,
        overlap=200
):
    chunks = []

    for document in documents:

        text = document["text"]
        metadata = document["metadata"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end]

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": metadata
                }
            )

            start += chunk_size - overlap

    return chunks


def get_embedding(text):
    embedding = embedding_model.encode(text)
    return embedding.tolist()


def save_to_vector_db(chunks):
    print("DB_FOLDER =", DB_FOLDER)
    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )
    print("Collections before:",
          client.list_collections())
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )
    print("Created collection:",
          collection.name)

    print("Collections after:",
          client.list_collections())

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for i, chunk in enumerate(chunks):

        ids.append(f"chunk_{i}")

        documents.append(
            chunk["text"]
        )

        metadatas.append(
            chunk["metadata"]
        )

        embeddings.append(
            get_embedding(chunk["text"])
        )

        print(
            f"Embedding {i + 1}/{len(chunks)}"
        )

    # Optional: clear old data
    try:
        existing = collection.get()

        if existing["ids"]:
            collection.delete(
                ids=existing["ids"]
            )
    except Exception:
        pass

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(
        f"\nSaved {len(chunks)} chunks to ChromaDB"
    )


if __name__ == "__main__":

    import sys

    print(
        "Python executable:",
        sys.executable
    )

    print(
        "Python version:",
        sys.version
    )

    project_root = (
        Path(__file__).parent.parent
    )

    data_folder = (
        project_root / "data"
    )

    all_pages = []

    for file in data_folder.iterdir():

        if file.suffix.lower() == ".pdf":

            print(
                f"Reading: {file.name}"
            )

            pages = extract_pdf(
                str(file)
            )

            all_pages.extend(
                pages
            )

    chunks = chunk_documents(
        all_pages
    )

    print(
        f"\nPages: {len(all_pages)}"
    )

    print(
        f"Chunks: {len(chunks)}"
    )

    save_to_vector_db(
        chunks
    )
