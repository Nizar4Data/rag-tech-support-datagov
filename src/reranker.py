import logging
import math
from dataclasses import dataclass
from typing import Any

from src.config import Settings, settings
from src.retriever import RetrievedCandidate

logger = logging.getLogger("reranker")


@dataclass(frozen=True)
class RankedDocument:
    """Candidate document scored and calibrated by the Cross-Encoder reranker."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    rrf_score: float
    rerank_score: float


@dataclass(frozen=True)
class RerankResult:
    """Output of Agent 3 containing Top-K verified documents or an abstention signal."""

    documents: list[RankedDocument]
    should_abstain: bool
    max_score: float
    abstention_reason: str | None = None


class CrossEncoderReranker:
    """
    Agent 3: Cross-Encoder Reranker (Nogueira & Cho, 2019) enforcing strict Top-K
    context selection to mitigate Lost-in-the-Middle degradation (Liu et al., 2024)
    and CRAG corrective abstention below threshold tau (Yan et al., 2024).
    """

    def __init__(
        self,
        cfg: Settings = settings,
        cross_encoder: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self._cross_encoder = cross_encoder

    def _get_cross_encoder(self) -> Any:
        """Lazy-loads the SentenceTransformers CrossEncoder only on first rerank() call."""
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            logger.info("Lazy-loading CrossEncoder model: %s", self.cfg.CROSS_ENCODER_MODEL)
            self._cross_encoder = CrossEncoder(self.cfg.CROSS_ENCODER_MODEL)
        return self._cross_encoder

    @staticmethod
    def _sigmoid(logit: float) -> float:
        """
        Numerically stable sigmoid converting raw MS-MARCO Cross-Encoder logits
        into a calibrated relevance score within [0.0, 1.0].
        """
        if math.isnan(logit):
            return 0.0
        if logit >= 0.0:
            z = math.exp(-logit)
            return 1.0 / (1.0 + z)
        z = math.exp(logit)
        return z / (1.0 + z)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedCandidate],
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RerankResult:
        """
        Scores (query, candidate.text) pairs, sorts by calibrated rerank_score,
        enforces CRAG abstention if max_score < tau, and caps output to Top-K.
        """
        k = top_k if top_k is not None else self.cfg.TOP_K
        tau = threshold if threshold is not None else self.cfg.ABSTENTION_THRESHOLD

        if k <= 0:
            raise ValueError(f"top_k must be strictly positive, got {k}.")

        if not query or not query.strip():
            return RerankResult(
                documents=[],
                should_abstain=True,
                max_score=0.0,
                abstention_reason="Empty query cannot be grounded against retrieved context.",
            )

        if not candidates:
            return RerankResult(
                documents=[],
                should_abstain=True,
                max_score=0.0,
                abstention_reason="No candidate documents were retrieved prior to reranking.",
            )

        model = self._get_cross_encoder()
        pairs = [(query, candidate.text) for candidate in candidates]
        raw_logits = model.predict(pairs)

        scored_docs: list[RankedDocument] = []
        for candidate, raw_logit in zip(candidates, raw_logits):
            calibrated_score = self._sigmoid(float(raw_logit))
            scored_docs.append(
                RankedDocument(
                    chunk_id=candidate.chunk_id,
                    text=candidate.text,
                    metadata=dict(candidate.metadata),
                    rrf_score=float(candidate.rrf_score),
                    rerank_score=calibrated_score,
                )
            )

        scored_docs.sort(key=lambda doc: doc.rerank_score, reverse=True)
        max_score = scored_docs[0].rerank_score if scored_docs else 0.0

        if max_score < tau:
            reason = (
                f"Maximum Cross-Encoder relevance score ({max_score:.4f}) is below "
                f"CRAG abstention threshold tau={tau:.4f}."
            )
            logger.info("Triggering CRAG abstention: %s", reason)
            return RerankResult(
                documents=[],
                should_abstain=True,
                max_score=max_score,
                abstention_reason=reason,
            )

        verified_top_k = [doc for doc in scored_docs if doc.rerank_score >= tau][:k]
        return RerankResult(
            documents=verified_top_k,
            should_abstain=False,
            max_score=max_score,
            abstention_reason=None,
        )
