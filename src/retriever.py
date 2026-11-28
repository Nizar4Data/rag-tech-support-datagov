import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.config import Settings, settings
from src.ingestion import get_chroma_collection, tokenize_for_bm25

logger = logging.getLogger("retriever")


@dataclass
class RetrievedCandidate:
    """Candidate document chunk returned by Dense, BM25, or fused RRF retrieval."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


class _MultiQuerySchema(BaseModel):
    """Structured JSON output schema for Multi-Query expansion."""

    queries: list[str] = Field(
        description="Distinct technical search reformulations in English."
    )


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = settings.RRF_K,
) -> dict[str, float]:
    """
    Computes Reciprocal Rank Fusion scores (Cormack et al., 2009) across multiple
    ordered lists of chunk IDs: score(d) = sum(1 / (k + rank_i(d))).
    Returns a dictionary mapping chunk_id -> rrf_score sorted descending.
    """
    if k <= 0:
        raise ValueError(f"RRF constant k must be strictly positive, got {k}.")

    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, chunk_id in enumerate(ranked_list, start=1):
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank))

    sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return dict(sorted_items)


class HybridRetriever:
    """
    Hybrid Retrieval engine combining ChromaDB Cosine similarity and BM25Okapi
    lexical matching fused via Reciprocal Rank Fusion (RRF, k=60), with parallel
    Multi-Query + HyDE expansion (Gao et al., ACL 2023) for complex queries.
    """

    def __init__(
        self,
        cfg: Settings = settings,
        ai_client: Any | None = None,
        collection: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.ai_client = ai_client or genai.Client()
        self.collection = collection or get_chroma_collection(
            chroma_dir=cfg.CHROMA_DIR,
            collection_name=cfg.CHROMA_COLLECTION,
            reset=False,
        )
        self._bm25_records: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self.last_expansion_details: dict[str, Any] = {}
        self._load_bm25_index()

    def _load_bm25_index(self) -> None:
        """Loads the persisted BM25 JSON payload built during ingestion."""
        if not self.cfg.BM25_INDEX_PATH.exists():
            logger.warning(
                "BM25 index file not found at %s. Sparse search will return empty results.",
                self.cfg.BM25_INDEX_PATH,
            )
            self._bm25_records = []
            self._bm25 = None
            return

        payload = json.loads(self.cfg.BM25_INDEX_PATH.read_text(encoding="utf-8"))
        records = payload.get("documents", []) if isinstance(payload, dict) else payload
        self._bm25_records = list(records)
        tokenized_corpus = [rec.get("tokens", []) for rec in self._bm25_records]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def reload_indexes(self) -> None:
        """Reloads ChromaDB collection and BM25 index from disk."""
        self.collection = get_chroma_collection(
            chroma_dir=self.cfg.CHROMA_DIR,
            collection_name=self.cfg.CHROMA_COLLECTION,
            reset=False,
        )
        self._load_bm25_index()

    def _embed_query(self, query: str) -> list[float]:
        """Extracts query embedding vector safely from response.embeddings[0].values."""
        response = self.ai_client.models.embed_content(
            model=self.cfg.EMBEDDING_MODEL,
            contents=query,
        )
        return list(response.embeddings[0].values)

    def _dense_search(
        self,
        query: str,
        top_n: int,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Executes Cosine dense vector search and unpacks ChromaDB nested lists safely."""
        if top_n <= 0:
            return []

        count = self.collection.count()
        if count == 0:
            return []

        query_vector = self._embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_n, count),
            include=["documents", "metadatas", "distances"],
        )

        # P0 Fix: safely unpack nested ChromaDB lists ([0])
        ids_list = (results.get("ids") or [[]])[0]
        docs_list = (results.get("documents") or [[]])[0]
        metas_list = (results.get("metadatas") or [[]])[0]

        hits: list[tuple[str, str, dict[str, Any]]] = []
        for chunk_id, doc_text, meta in zip(ids_list, docs_list, metas_list):
            hits.append((chunk_id, doc_text, dict(meta or {})))
        return hits

    def _sparse_search(
        self,
        query: str,
        top_n: int,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Executes BM25Okapi lexical search using the shared technical tokenizer."""
        if top_n <= 0 or self._bm25 is None or not self._bm25_records:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        hits: list[tuple[str, str, dict[str, Any]]] = []
        for idx in ranked_indices:
            if float(scores[idx]) <= 0.0:
                break
            rec = self._bm25_records[idx]
            hits.append((rec["chunk_id"], rec["text"], dict(rec.get("metadata", {}))))
            if len(hits) >= top_n:
                break
        return hits

    def _fuse_hits(
        self,
        dense_lists: list[list[tuple[str, str, dict[str, Any]]]],
        sparse_lists: list[list[tuple[str, str, dict[str, Any]]]],
        top_n: int,
    ) -> list[RetrievedCandidate]:
        """Merges multiple dense and sparse hit lists using RRF (k=settings.RRF_K)."""
        if top_n <= 0:
            return []

        payload_map: dict[str, tuple[str, dict[str, Any]]] = {}
        best_dense_rank: dict[str, int] = {}
        best_bm25_rank: dict[str, int] = {}
        ranked_id_lists: list[list[str]] = []

        for d_list in dense_lists:
            if not d_list:
                continue
            id_list: list[str] = []
            for rank, (cid, text, meta) in enumerate(d_list, start=1):
                payload_map.setdefault(cid, (text, meta))
                if cid not in best_dense_rank or rank < best_dense_rank[cid]:
                    best_dense_rank[cid] = rank
                id_list.append(cid)
            ranked_id_lists.append(id_list)

        for s_list in sparse_lists:
            if not s_list:
                continue
            id_list = []
            for rank, (cid, text, meta) in enumerate(s_list, start=1):
                payload_map.setdefault(cid, (text, meta))
                if cid not in best_bm25_rank or rank < best_bm25_rank[cid]:
                    best_bm25_rank[cid] = rank
                id_list.append(cid)
            ranked_id_lists.append(id_list)

        if not ranked_id_lists:
            return []

        fused_scores = reciprocal_rank_fusion(ranked_id_lists, k=self.cfg.RRF_K)
        candidates: list[RetrievedCandidate] = []
        for cid, rrf_score in list(fused_scores.items())[:top_n]:
            text, meta = payload_map[cid]
            candidates.append(
                RetrievedCandidate(
                    chunk_id=cid,
                    text=text,
                    metadata=meta,
                    rrf_score=rrf_score,
                    dense_rank=best_dense_rank.get(cid),
                    bm25_rank=best_bm25_rank.get(cid),
                )
            )
        return candidates

    def generate_multi_queries(self, query: str) -> list[str]:
        """Generates settings.MULTI_QUERY_COUNT search reformulations via structured JSON."""
        count = self.cfg.MULTI_QUERY_COUNT
        prompt = (
            f"Generate {count} distinct, concise English search queries to retrieve "
            "Data.gov CKAN / DCAT-US 3.0 API and Python SDK documentation required to answer:\n"
            f"Original Query: {query}"
        )
        try:
            response = self.ai_client.models.generate_content(
                model=self.cfg.EXPANSION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_MultiQuerySchema,
                    temperature=0.2,
                ),
            )
            parsed = _MultiQuerySchema.model_validate_json((response.text or "").strip())
            return [q.strip() for q in parsed.queries if q.strip()][:count]
        except Exception as exc:
            logger.warning("Multi-Query generation failed (%s). Falling back to base query.", exc)
            return []

    def generate_hyde_passage(self, query: str) -> str:
        """
        HyDE (Gao et al., ACL 2023): Generates a hypothetical technical documentation
        passage answering the user query to improve dense semantic alignment.
        """
        prompt = (
            "Write a concise, objective Data.gov CKAN API and Python troubleshooting "
            "documentation excerpt (maximum 120 words) that directly answers the query below. "
            "Mention relevant CKAN endpoints, HTTP status codes, and Python `requests` patterns.\n"
            f"Query: {query}"
        )
        try:
            response = self.ai_client.models.generate_content(
                model=self.cfg.EXPANSION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            return (response.text or "").strip()
        except Exception as exc:
            logger.warning("HyDE passage generation failed (%s). Proceeding without HyDE.", exc)
            return ""

    def retrieve_simple(
        self,
        query: str,
        top_n: int = settings.RETRIEVAL_CANDIDATES_K,
    ) -> list[RetrievedCandidate]:
        """
        Simple Branch: Executes Dense Cosine + Sparse BM25 directly on the user query
        and merges ranked lists via Reciprocal Rank Fusion (k=60).
        """
        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_future = pool.submit(self._dense_search, query, top_n)
            sparse_future = pool.submit(self._sparse_search, query, top_n)
            dense_hits = dense_future.result()
            sparse_hits = sparse_future.result()

        self.last_expansion_details = {
            "branch": "SIMPLE",
            "sub_queries": [],
            "hyde_used": False,
        }
        return self._fuse_hits(
            dense_lists=[dense_hits],
            sparse_lists=[sparse_hits],
            top_n=top_n,
        )

    def retrieve_complex(
        self,
        query: str,
        top_n: int = settings.RETRIEVAL_CANDIDATES_K,
    ) -> list[RetrievedCandidate]:
        """
        Complex Branch: Generates Multi-Query variants and a HyDE hypothetical passage
        in parallel, executes Dense + BM25 across all query variants (plus Dense on HyDE),
        and merges every ranked list via Reciprocal Rank Fusion (k=60).
        Falls back safely to the original query if expansion fails.
        """
        with ThreadPoolExecutor(max_workers=2) as expansion_pool:
            mq_future = expansion_pool.submit(self.generate_multi_queries, query)
            hyde_future = expansion_pool.submit(self.generate_hyde_passage, query)
            sub_queries = mq_future.result()
            hyde_passage = hyde_future.result()

        all_queries = [query] + sub_queries
        max_workers = min(8, max(2, len(all_queries) * 2 + 1))

        dense_lists: list[list[tuple[str, str, dict[str, Any]]]] = []
        sparse_lists: list[list[tuple[str, str, dict[str, Any]]]] = []

        with ThreadPoolExecutor(max_workers=max_workers) as search_pool:
            dense_futures = [search_pool.submit(self._dense_search, q, top_n) for q in all_queries]
            sparse_futures = [search_pool.submit(self._sparse_search, q, top_n) for q in all_queries]
            hyde_future_search = (
                search_pool.submit(self._dense_search, hyde_passage, top_n)
                if hyde_passage
                else None
            )

            for fut in dense_futures:
                dense_lists.append(fut.result())
            for fut in sparse_futures:
                sparse_lists.append(fut.result())
            if hyde_future_search is not None:
                dense_lists.append(hyde_future_search.result())

        self.last_expansion_details = {
            "branch": "COMPLEX",
            "sub_queries": sub_queries,
            "hyde_used": bool(hyde_passage),
            "ranked_list_count": sum(1 for lst in (dense_lists + sparse_lists) if lst),
        }
        return self._fuse_hits(
            dense_lists=dense_lists,
            sparse_lists=sparse_lists,
            top_n=top_n,
        )
