"""
ingest.py
Reads all .txt, .pdf, and .docx files from the docs/ folder, splits them
into chunks, embeds each chunk, and stores them in a local ChromaDB collection.

Run this once (or whenever you add/change documents):
    python ingest.py
"""

import os
import logging

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
logging.getLogger("chromadb").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb
from chromadb.config import Settings

try:
    from chromadb.telemetry.product.posthog import Posthog
    Posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document

DOCS_FOLDER = "docs"
DB_FOLDER = "chroma_db"
COLLECTION_NAME = "my_documents"
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 50    # overlap between chunks so context isn't cut off


def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf(path):
    reader = PdfReader(path)
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def read_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text)


def load_documents(folder):
    """Read every .txt, .pdf, and .docx file in the folder and return (filename, text) pairs."""
    documents = []
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        try:
            if filename.endswith(".txt"):
                documents.append((filename, read_txt(path)))
            elif filename.endswith(".pdf"):
                documents.append((filename, read_pdf(path)))
            elif filename.endswith(".docx"):
                documents.append((filename, read_docx(path)))
        except Exception as e:
            print(f"  Skipping {filename} (couldn't read it: {e})")
    return documents


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks so the model gets manageable pieces."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def main():
    print("Loading embedding model (first run downloads it, ~90MB)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Reading documents from docs/ ...")
    documents = load_documents(DOCS_FOLDER)
    if not documents:
        print(f"No .txt files found in '{DOCS_FOLDER}/'. Add some and re-run.")
        return

    client = chromadb.PersistentClient(
        path=DB_FOLDER,
        settings=Settings(anonymized_telemetry=False),
    )
    # Wipe and recreate the collection so re-running ingest.py doesn't duplicate data
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for filename, text in documents:
        chunks = chunk_text(text)
        print(f"  {filename}: {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}-{i}")
            all_metadatas.append({"source": filename})

    print(f"Embedding {len(all_chunks)} chunks total...")
    embeddings = embedder.encode(all_chunks).tolist()

    collection.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metadatas,
    )

    print(f"Done. Stored {len(all_chunks)} chunks in '{DB_FOLDER}/'.")


if __name__ == "__main__":
    main()
