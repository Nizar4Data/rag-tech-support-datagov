import logging
import time
from dataclasses import dataclass
from typing import Any

from src.config import Settings, settings
from src.generator import GenerationResult, GroundedGenerator
from src.reranker import CrossEncoderReranker, RankedDocument, RerankResult
from src.retriever import HybridRetriever, RetrievedCandidate
from src.router import QueryRoute, QueryRouter, RoutingDecision
from src.tools import escalate_ticket

logger = logging.getLogger("pipeline")


@dataclass(frozen=True)
class PipelineResponse:
    """Structured end-to-end output emitted by the Adaptive RAG pipeline."""

    answer: str
    route: QueryRoute
    routing_reason: str
    sources: list[dict[str, Any]]
    citations: list[str]
    abstained: bool
    is_verified: bool
    ticket: dict[str, Any] | None
    latency_ms: float
    model_used: str


class AdaptiveRAGPipeline:
    """
    End-to-end Adaptive RAG orchestrator (Jeong et al., NAACL 2024):
      Step 0: Query Complexity & Scope Routing (QueryRouter)
      Step 1/2: Hybrid Dense + BM25 + RRF (Simple) or Multi-Query + HyDE + RRF (Complex)
      Step 3: Cross-Encoder Top-K Reranking + CRAG Abstention Gate
      Step 4: XML-Escaped Grounded Generation + Self-RAG Faithfulness Verification
    """

    def __init__(
        self,
        cfg: Settings = settings,
        router: QueryRouter | None = None,
        retriever: HybridRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        generator: GroundedGenerator | None = None,
    ) -> None:
        self.cfg = cfg
        self.router = router or QueryRouter(cfg=cfg)
        self.retriever = retriever or HybridRetriever(cfg=cfg)
        self.reranker = reranker or CrossEncoderReranker(cfg=cfg)
        self.generator = generator or GroundedGenerator(cfg=cfg)

    @staticmethod
    def _serialize_sources(documents: list[RankedDocument]) -> list[dict[str, Any]]:
        """Formats retained Top-K RankedDocuments into structured provenance records."""
        return [
            {
                "chunk_id": doc.chunk_id,
                "source": str(doc.metadata.get("source", "unknown_source")),
                "section": str(doc.metadata.get("section", "Unknown Section")),
                "rerank_score": round(float(doc.rerank_score), 4),
            }
            for doc in documents
        ]

    @staticmethod
    def _format_abstention_message(
        ticket: dict[str, Any],
        detail: str,
    ) -> str:
        """Builds a polite, professional English abstention and Tier-3 escalation notice."""
        return (
            "1. **Diagnosis**: This request cannot be answered with high confidence from the "
            f"verified Data.gov CKAN / DCAT-US 3.0 documentation ({detail}).\n"
            "2. **Resolution**: To guarantee zero hallucination, your issue has been safely "
            f"escalated to Tier-3 human technical support under Ticket ID "
            f"`{ticket['ticket_id']}` (estimated SLA: 2 business hours).\n"
            "3. **Reference**: Safe abstention triggered via `escalate_ticket`."
        )

    def run(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> PipelineResponse:
        """Executes the full Adaptive RAG pipeline for a single user query."""
        pipeline_start = time.perf_counter()

        # Step 0: Adaptive Query Complexity & Scope Routing
        decision: RoutingDecision = self.router.route(query=query, history=history)
        if decision.route == QueryRoute.OUT_OF_SCOPE:
            ticket = escalate_ticket(
                query=query,
                reason=f"Out-of-scope query blocked by Agent 0: {decision.reason}",
                route=decision.route.value,
                max_score=0.0,
                cfg=self.cfg,
            )
            elapsed_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            return PipelineResponse(
                answer=self._format_abstention_message(
                    ticket=ticket,
                    detail="query is outside the Data.gov API and Python SDK support domain",
                ),
                route=decision.route,
                routing_reason=decision.reason,
                sources=[],
                citations=[],
                abstained=True,
                is_verified=True,
                ticket=ticket,
                latency_ms=elapsed_ms,
                model_used="none",
            )

        # Steps 1 or 2: Hybrid Retrieval Branch
        candidates: list[RetrievedCandidate]
        if decision.route == QueryRoute.SIMPLE:
            candidates = self.retriever.retrieve_simple(query=query)
        else:
            candidates = self.retriever.retrieve_complex(query=query)

        # Step 3: Cross-Encoder Reranking (Top-K) + CRAG Abstention Threshold
        rerank_result: RerankResult = self.reranker.rerank(
            query=query,
            candidates=candidates,
        )
        if rerank_result.should_abstain:
            reason = rerank_result.abstention_reason or (
                f"Retrieved context fell below CRAG threshold tau={self.cfg.ABSTENTION_THRESHOLD}."
            )
            ticket = escalate_ticket(
                query=query,
                reason=reason,
                route=decision.route.value,
                max_score=rerank_result.max_score,
                cfg=self.cfg,
            )
            elapsed_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            return PipelineResponse(
                answer=self._format_abstention_message(
                    ticket=ticket,
                    detail="no retrieved documentation met the minimum relevance threshold",
                ),
                route=decision.route,
                routing_reason=decision.reason,
                sources=[],
                citations=[],
                abstained=True,
                is_verified=True,
                ticket=ticket,
                latency_ms=elapsed_ms,
                model_used="none",
            )

        sources = self._serialize_sources(rerank_result.documents)

        # Step 4: XML-Escaped Grounded Generation + Self-RAG Verification
        gen_result: GenerationResult = self.generator.generate(
            query=query,
            documents=rerank_result.documents,
            history=history,
        )
        if not gen_result.is_verified:
            logger.warning(
                "Self-RAG rejected generated draft (%s). Escalating ticket.",
                gen_result.verification_notes,
            )
            ticket = escalate_ticket(
                query=query,
                reason=f"Self-RAG verification failed: {gen_result.verification_notes}",
                route=decision.route.value,
                max_score=rerank_result.max_score,
                cfg=self.cfg,
            )
            elapsed_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            return PipelineResponse(
                answer=self._format_abstention_message(
                    ticket=ticket,
                    detail="draft answer failed Self-RAG groundedness verification",
                ),
                route=decision.route,
                routing_reason=decision.reason,
                sources=sources,
                citations=[],
                abstained=True,
                is_verified=False,
                ticket=ticket,
                latency_ms=elapsed_ms,
                model_used=gen_result.model_used,
            )

        elapsed_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
        return PipelineResponse(
            answer=gen_result.answer,
            route=decision.route,
            routing_reason=decision.reason,
            sources=sources,
            citations=gen_result.citations,
            abstained=False,
            is_verified=True,
            ticket=None,
            latency_ms=elapsed_ms,
            model_used=gen_result.model_used,
        )
