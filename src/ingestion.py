import os
import chromadb
from pypdf import PdfReader
from google import genai

ai_client = genai.Client()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="datagov_support_docs")


def extract_text(filepath: str) -> str:
    """Extracts plain text from PDF, Markdown, or TXT files."""
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        return "\n".join([page.extract_text() or "" for page in reader.pages])
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into overlapping chunks to preserve semantic context."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def ingest_documents(raw_folder: str = "./data/raw"):
    """Reads all files in data/raw, generates Gemini embeddings, and stores them in ChromaDB."""
    if not os.path.exists(raw_folder):
        print(f"Folder {raw_folder} not found.")
        return

    doc_id = 0
    for filename in os.listdir(raw_folder):
        filepath = os.path.join(raw_folder, filename)
        if not os.path.isfile(filepath) or filename.startswith("."):
            continue

        print(f"Indexing: {filename}...")
        text = extract_text(filepath)
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            emb_response = ai_client.models.embed_content(
                model="gemini-embedding-2",
                contents=chunk,
            )
            vector = emb_response.embeddings[0].values

            collection.add(
                ids=[f"doc_{doc_id}_{i}"],
                embeddings=[vector],
                documents=[chunk],
                metadatas=[{"source": filename, "chunk_index": i}],
            )
        doc_id += 1
    print("Ingestion completed successfully!")


if __name__ == "__main__":
    ingest_documents()
