import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Centralized configuration for the Adaptive RAG pipeline."""

    # Filesystem paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = Path(os.getenv("RAG_DATA_DIR", "./data"))
    CHROMA_DIR: Path = Path(os.getenv("RAG_CHROMA_DIR", "./chroma_db"))
    CHROMA_COLLECTION: str = os.getenv("RAG_CHROMA_COLLECTION", "datagov_support_docs")
    BM25_INDEX_PATH: Path = Path(os.getenv("RAG_BM25_PATH", "./chroma_db/bm25_index.json"))
    ESCALATION_LOG_PATH: Path = Path(
        os.getenv("RAG_ESCALATION_LOG", "./data/escalated_tickets.jsonl")
    )

    # Gemini and Cross-Encoder models
    EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    ROUTER_MODEL: str = os.getenv("GEMINI_ROUTER_MODEL", "gemini-2.5-flash")
    EXPANSION_MODEL: str = os.getenv("GEMINI_EXPANSION_MODEL", "gemini-2.5-flash")
    VERIFIER_MODEL: str = os.getenv("GEMINI_VERIFIER_MODEL", "gemini-2.5-flash")
    GENERATOR_MODELS: tuple[str, ...] = (
        "gemini-2.5-flash",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    )
    CROSS_ENCODER_MODEL: str = os.getenv(
        "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Hierarchical Markdown chunking parameters (overlap must remain < max_chunk_size)
    MAX_CHUNK_SIZE: int = int(os.getenv("RAG_MAX_CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

    # Hybrid retrieval & Reciprocal Rank Fusion (Cormack et al., 2009)
    RRF_K: int = int(os.getenv("RAG_RRF_K", "60"))
    RETRIEVAL_CANDIDATES_K: int = int(os.getenv("RAG_CANDIDATES_K", "15"))
    MULTI_QUERY_COUNT: int = int(os.getenv("RAG_MULTI_QUERY_COUNT", "3"))

    # Cross-Encoder re-ranking (Liu et al., 2024) & CRAG abstention (Yan et al., 2024)
    TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))
    ABSTENTION_THRESHOLD: float = float(os.getenv("RAG_ABSTENTION_THRESHOLD", "0.25"))

    # Generation and bounded conversation memory
    MAX_HISTORY_TURNS: int = int(os.getenv("RAG_MAX_HISTORY_TURNS", "5"))
    TEMPERATURE: float = float(os.getenv("RAG_TEMPERATURE", "0.1"))


settings = Settings()

# Convenient module-level exports
RRF_K: int = settings.RRF_K
TOP_K: int = settings.TOP_K
ABSTENTION_THRESHOLD: float = settings.ABSTENTION_THRESHOLD
MAX_HISTORY_TURNS: int = settings.MAX_HISTORY_TURNS
MAX_CHUNK_SIZE: int = settings.MAX_CHUNK_SIZE
CHUNK_OVERLAP: int = settings.CHUNK_OVERLAP
