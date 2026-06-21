# Document Q&A Bot

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about PDF documents.

## Features

- PDF document ingestion
- Text chunking
- Vector embeddings using Sentence Transformers
- ChromaDB vector database
- Semantic search
- Streamlit web interface

## Installation

pip install -r requirements.txt

## Ingest documents

python src/ingest.py

## Run application

streamlit run src/app.py