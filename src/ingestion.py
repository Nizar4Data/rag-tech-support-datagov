import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from google import genai
from rank_bm25 import BM25Okapi

from src.chunker import DocumentChunk, chunk_markdown
from src.config import Settings, settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingestion")

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+(?:[.=/-][a-z0-9_]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Tokenizes technical documentation for BM25 while preserving compound
    identifiers (e.g., package_show, time.sleep, verify=false) and emitting
    individual sub-tokens for high lexical recall.
    """
    lowered = text.lower()
    raw_tokens = TOKEN_PATTERN.findall(lowered)
    tokens: list[str] = []
    for token in raw_tokens:
        tokens.append(token)
        sub_parts = re.split(r"[.=/-]+", token)
        if len(sub_parts) > 1:
            tokens.extend(part for part in sub_parts if part)
    return tokens


def get_chroma_collection(
    chroma_dir: Path,
    collection_name: str,
    reset: bool = False,
) -> chromadb.Collection:
    """
    Creates or opens a persistent ChromaDB collection configured strictly
    with Cosine distance space (hnsw:space = cosine).
    """
    chroma_dir.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        try:
            chroma_client.delete_collection(name=collection_name)
            logger.info("Reset existing ChromaDB collection '%s'.", collection_name)
        except Exception:
            pass

    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _discover_markdown_files(data_dir: Path) -> list[Path]:
    """Discovers all non-hidden Markdown (.md) files recursively under data_dir."""
    if not data_dir.exists():
        return []
    return sorted(
        path
        for path in data_dir.rglob("*.md")
        if path.is_file() and not path.name.startswith(".")
    )


def _generate_embeddings(
    ai_client: Any,
    model_name: str,
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """
    Calls Google GenAI embed_content and extracts float vectors cleanly from
    response.embeddings using [emb.values for emb in response.embeddings].
    """
    vectors: list[list[float]] = []
    for idx in range(0, len(texts), batch_size):
        batch = texts[idx : idx + batch_size]
        response = ai_client.models.embed_content(
            model=model_name,
            contents=batch,
        )
        batch_vectors = [list(emb.values) for emb in response.embeddings]
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(batch)}, got {len(batch_vectors)}."
            )
        vectors.extend(batch_vectors)
    return vectors


def _save_bm25_index(
    bm25_records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Validates BM25Okapi construction over tokenized chunks and atomically
    persists the lexical index payload as JSON.
    """
    tokenized_corpus = [record["tokens"] for record in bm25_records]
    bm25_model = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    payload = {
        "tokenizer": "technical_v1",
        "corpus_size": len(bm25_records),
        "avg_doc_length": float(getattr(bm25_model, "avgdl", 0.0)) if bm25_model else 0.0,
        "documents": bm25_records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, output_path)


def ingest_documents(
    data_dir: Path | str | None = None,
    cfg: Settings = settings,
    ai_client: Any | None = None,
    reset_index: bool = True,
) -> list[DocumentChunk]:
    """
    Loads Markdown files from settings.DATA_DIR, splits them hierarchically,
    indexes dense embeddings in ChromaDB (Cosine space), and builds a parallel
    BM25 lexical index persisted to settings.BM25_INDEX_PATH.
    """
    target_dir = Path(data_dir) if data_dir is not None else cfg.DATA_DIR
    markdown_files = _discover_markdown_files(target_dir)

    if not markdown_files:
        logger.warning("No Markdown (.md) files found in %s.", target_dir)
        return []

    client = ai_client or genai.Client()
    collection = get_chroma_collection(
        chroma_dir=cfg.CHROMA_DIR,
        collection_name=cfg.CHROMA_COLLECTION,
        reset=reset_index,
    )

    all_chunks: list[DocumentChunk] = []
    bm25_records: list[dict[str, Any]] = []

    for filepath in markdown_files:
        logger.info("Chunking and indexing Markdown file: %s", filepath.name)
        raw_text = filepath.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_markdown(
            text=raw_text,
            source=filepath.name,
            max_chunk_size=cfg.MAX_CHUNK_SIZE,
            overlap=cfg.CHUNK_OVERLAP,
        )
        if not chunks:
            logger.warning("Skipping empty file after chunking: %s", filepath.name)
            continue

        texts = [chunk.text for chunk in chunks]
        vectors = _generate_embeddings(
            ai_client=client,
            model_name=cfg.EMBEDDING_MODEL,
            texts=texts,
        )

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadatas,
        )

        for chunk in chunks:
            bm25_records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "tokens": tokenize_for_bm25(chunk.text),
                }
            )
            all_chunks.append(chunk)

    _save_bm25_index(bm25_records=bm25_records, output_path=cfg.BM25_INDEX_PATH)
    logger.info(
        "Ingestion completed: %d chunks indexed into ChromaDB (Cosine) and BM25 (%s).",
        len(all_chunks),
        cfg.BM25_INDEX_PATH,
    )
    return all_chunks


if __name__ == "__main__":
    ingest_documents()
