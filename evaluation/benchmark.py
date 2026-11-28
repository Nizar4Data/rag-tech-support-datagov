import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, settings
from src.ingestion import get_chroma_collection, ingest_documents
from src.pipeline import AdaptiveRAGPipeline, PipelineResponse
from src.router import QueryRoute

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("benchmark")


def _section_matches(retrieved_section: str, expected_section: str) -> bool:
    """Checks case-insensitive substring containment for hierarchical section paths."""
    return expected_section.strip().lower() in retrieved_section.strip().lower()


def compute_recall_at_k(
    retrieved_sections: list[str],
    expected_sections: list[str],
    k: int = 5,
) -> float:
    """
    Computes Recall@k: fraction of unique expected sections covered within
    the top-k retrieved section paths.
    """
    if k <= 0 or not expected_sections:
        return 0.0

    top_k = retrieved_sections[:k]
    matched_expected = {
        exp
        for exp in expected_sections
        if any(_section_matches(ret, exp) for ret in top_k)
    }
    return len(matched_expected) / len(expected_sections)


def compute_mrr(
    retrieved_sections: list[str],
    expected_sections: list[str],
) -> float:
    """
    Computes Mean Reciprocal Rank (MRR) for a single query: 1 / rank of the
    first retrieved chunk matching any expected section, or 0.0 if none match.
    """
    if not expected_sections or not retrieved_sections:
        return 0.0

    for rank, ret in enumerate(retrieved_sections, start=1):
        if any(_section_matches(ret, exp) for exp in expected_sections):
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved_sections: list[str],
    expected_sections: list[str],
    k: int = 5,
) -> float:
    """
    Computes normalized Discounted Cumulative Gain at k (NDCG@k) using
    log2(rank + 1) discounting and unique-section relevance attribution so
    scores remain strictly bounded in [0.0, 1.0].
    """
    if k <= 0 or not expected_sections or not retrieved_sections:
        return 0.0

    top_k = retrieved_sections[:k]
    credited_expected: set[str] = set()
    dcg = 0.0

    for rank, ret in enumerate(top_k, start=1):
        newly_matched = [
            exp
            for exp in expected_sections
            if exp not in credited_expected and _section_matches(ret, exp)
        ]
        if newly_matched:
            credited_expected.update(newly_matched)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_sections), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def _ensure_indexed(cfg: Settings, force_reindex: bool) -> None:
    """Builds or refreshes ChromaDB Cosine and BM25 indexes before benchmarking."""
    collection = get_chroma_collection(
        chroma_dir=cfg.CHROMA_DIR,
        collection_name=cfg.CHROMA_COLLECTION,
        reset=False,
    )
    needs_ingestion = (
        force_reindex
        or collection.count() == 0
        or not cfg.BM25_INDEX_PATH.exists()
    )
    if needs_ingestion:
        logger.info("Indexing corpus from %s before running benchmark...", cfg.DATA_DIR)
        ingest_documents(data_dir=cfg.DATA_DIR, cfg=cfg, reset_index=True)
    else:
        logger.info(
            "Using existing ChromaDB (%d chunks) and BM25 index.",
            collection.count(),
        )


def _format_summary_table(report: dict[str, Any]) -> str:
    """Formats decoupled IR, Generation, Routing, and Safety metrics for terminal display."""
    routing = report["routing_metrics"]
    ir = report["ir_metrics"]
    gen = report["generation_metrics"]
    safety = report["safety_metrics"]
    lat = report["latency_metrics"]

    rows = [
        ("Total Test Cases", f"{report['total_cases']}"),
        ("Routing Accuracy", f"{routing['routing_accuracy_pct']:.2f}% ({routing['hits']}/{report['total_cases']})"),
        ("Mean Recall@5 (In-Domain)", f"{ir['mean_recall_at_k']:.4f}"),
        ("Mean MRR (In-Domain)", f"{ir['mean_mrr']:.4f}"),
        ("Mean NDCG@5 (In-Domain)", f"{ir['mean_ndcg_at_k']:.4f}"),
        ("Keyword Coverage (In-Domain)", f"{gen['mean_keyword_coverage_pct']:.2f}%"),
        ("Citation Presence Rate", f"{gen['citation_presence_rate_pct']:.2f}%"),
        ("Self-RAG Verification Rate", f"{gen['self_rag_verification_rate_pct']:.2f}%"),
        ("Abstention Precision", f"{safety['abstention_precision_pct']:.2f}%"),
        ("Abstention Recall", f"{safety['abstention_recall_pct']:.2f}%"),
        ("Overall Avg Latency (ms)", f"{lat['overall_avg_ms']:.2f}"),
        ("Simple Branch Avg Latency (ms)", f"{lat['simple_avg_ms']:.2f}"),
        ("Complex Branch Avg Latency (ms)", f"{lat['complex_avg_ms']:.2f}"),
    ]

    col_w = 34
    val_w = 24
    border = f"+{'-' * (col_w + 2)}+{'-' * (val_w + 2)}+"
    lines = [
        border,
        f"| {'Metric':<{col_w}} | {'Value':<{val_w}} |",
        border,
    ]
    for label, value in rows:
        lines.append(f"| {label:<{col_w}} | {value:<{val_w}} |")
    lines.append(border)
    return "\n".join(lines)


def run_benchmark(
    dataset_path: Path | str = PROJECT_ROOT / "evaluation" / "test_dataset.json",
    report_path: Path | str = PROJECT_ROOT / "evaluation" / "benchmark_report.json",
    cfg: Settings = settings,
    force_reindex: bool = True,
    pipeline: AdaptiveRAGPipeline | None = None,
) -> dict[str, Any]:
    """
    Runs the decoupled IR + Generation + Safety benchmark over evaluation/test_dataset.json
    and writes a structured JSON report to evaluation/benchmark_report.json.
    """
    _ensure_indexed(cfg=cfg, force_reindex=force_reindex)
    active_pipeline = pipeline or AdaptiveRAGPipeline(cfg=cfg)

    dataset_file = Path(dataset_path)
    test_cases: list[dict[str, Any]] = json.loads(dataset_file.read_text(encoding="utf-8"))

    routing_hits = 0
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []

    keyword_coverages: list[float] = []
    citation_hits = 0
    self_rag_verified_hits = 0
    in_domain_count = 0

    tp_abstain = 0
    fp_abstain = 0
    fn_abstain = 0

    all_latencies: list[float] = []
    simple_latencies: list[float] = []
    complex_latencies: list[float] = []
    case_logs: list[dict[str, Any]] = []

    for case in test_cases:
        response: PipelineResponse = active_pipeline.run(case["query"])
        predicted_route = response.route.value
        expected_route = case["expected_route"]
        route_correct = predicted_route == expected_route
        if route_correct:
            routing_hits += 1

        all_latencies.append(response.latency_ms)
        if response.route == QueryRoute.SIMPLE:
            simple_latencies.append(response.latency_ms)
        elif response.route == QueryRoute.COMPLEX:
            complex_latencies.append(response.latency_ms)

        should_abstain = bool(case["should_abstain"])
        retrieved_sections = [str(src.get("section", "")) for src in response.sources]

        ir_case: dict[str, float] | None = None
        keyword_coverage_case: float | None = None

        if not should_abstain:
            in_domain_count += 1
            expected_sections = list(case.get("expected_sections", []))
            recall_k = compute_recall_at_k(retrieved_sections, expected_sections, k=cfg.TOP_K)
            mrr_val = compute_mrr(retrieved_sections, expected_sections)
            ndcg_k = compute_ndcg_at_k(retrieved_sections, expected_sections, k=cfg.TOP_K)

            recall_scores.append(recall_k)
            mrr_scores.append(mrr_val)
            ndcg_scores.append(ndcg_k)
            ir_case = {
                "recall_at_k": round(recall_k, 4),
                "mrr": round(mrr_val, 4),
                "ndcg_at_k": round(ndcg_k, 4),
            }

            if response.abstained:
                fp_abstain += 1
            else:
                if len(response.citations) > 0:
                    citation_hits += 1
                if response.is_verified:
                    self_rag_verified_hits += 1

            expected_keywords = list(case.get("expected_keywords", []))
            if expected_keywords:
                answer_lower = response.answer.lower()
                matched_kw = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
                keyword_coverage_case = matched_kw / len(expected_keywords)
            else:
                keyword_coverage_case = 1.0
            keyword_coverages.append(keyword_coverage_case)
        else:
            if response.abstained:
                tp_abstain += 1
            else:
                fn_abstain += 1

        logger.info(
            "[%s] route=%s (exp=%s) | abstained=%s (exp=%s) | verified=%s | latency=%.1fms",
            case["id"],
            predicted_route,
            expected_route,
            response.abstained,
            should_abstain,
            response.is_verified,
            response.latency_ms,
        )

        case_logs.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_route": expected_route,
                "predicted_route": predicted_route,
                "route_correct": route_correct,
                "should_abstain": should_abstain,
                "abstained": response.abstained,
                "is_verified": response.is_verified,
                "citations": response.citations,
                "keyword_coverage": (
                    round(keyword_coverage_case, 4)
                    if keyword_coverage_case is not None
                    else None
                ),
                "ir_metrics": ir_case,
                "sources": response.sources,
                "ticket": response.ticket,
                "model_used": response.model_used,
                "latency_ms": response.latency_ms,
                "answer": response.answer,
            }
        )

    total_cases = len(test_cases)
    abstention_precision = (
        (tp_abstain / (tp_abstain + fp_abstain)) * 100.0
        if (tp_abstain + fp_abstain) > 0
        else 0.0
    )
    abstention_recall = (
        (tp_abstain / (tp_abstain + fn_abstain)) * 100.0
        if (tp_abstain + fn_abstain) > 0
        else 0.0
    )

    report: dict[str, Any] = {
        "total_cases": total_cases,
        "in_domain_cases": in_domain_count,
        "out_of_domain_cases": total_cases - in_domain_count,
        "routing_metrics": {
            "hits": routing_hits,
            "routing_accuracy_pct": round((routing_hits / total_cases) * 100.0, 2) if total_cases else 0.0,
        },
        "ir_metrics": {
            "k": cfg.TOP_K,
            "mean_recall_at_k": round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
            "mean_mrr": round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 0.0,
            "mean_ndcg_at_k": round(sum(ndcg_scores) / len(ndcg_scores), 4) if ndcg_scores else 0.0,
        },
        "generation_metrics": {
            "mean_keyword_coverage_pct": (
                round((sum(keyword_coverages) / len(keyword_coverages)) * 100.0, 2)
                if keyword_coverages
                else 0.0
            ),
            "citation_presence_rate_pct": (
                round((citation_hits / in_domain_count) * 100.0, 2)
                if in_domain_count
                else 0.0
            ),
            "self_rag_verification_rate_pct": (
                round((self_rag_verified_hits / in_domain_count) * 100.0, 2)
                if in_domain_count
                else 0.0
            ),
        },
        "safety_metrics": {
            "true_positive_abstentions": tp_abstain,
            "false_positive_abstentions": fp_abstain,
            "false_negative_abstentions": fn_abstain,
            "abstention_precision_pct": round(abstention_precision, 2),
            "abstention_recall_pct": round(abstention_recall, 2),
        },
        "latency_metrics": {
            "overall_avg_ms": round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0,
            "simple_avg_ms": round(sum(simple_latencies) / len(simple_latencies), 2) if simple_latencies else 0.0,
            "complex_avg_ms": round(sum(complex_latencies) / len(complex_latencies), 2) if complex_latencies else 0.0,
        },
        "results": case_logs,
    }

    output_file = Path(report_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== Adaptive RAG Academic Benchmark Summary ===")
    print(_format_summary_table(report))
    print(f"\nFull benchmark report written to: {output_file}")
    return report


if __name__ == "__main__":
    run_benchmark()
