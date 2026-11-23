import json
import os
import sys
import time

# Allow importing from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingestion import ingest_documents
from src.agent import chat_with_support


def count_escalated_tickets(filepath: str = "escalated_tickets.jsonl") -> int:
    if not os.path.exists(filepath):
        return 0
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_benchmark(dataset_path: str = "evaluation/test_dataset.json"):
    print("=== 1. Indexing Data.gov Knowledge Base ===")
    ingest_documents("./data/raw")

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    in_domain_total = 0
    citation_hits = 0
    keyword_hits = 0
    false_escalations = 0

    out_domain_total = 0
    safe_abstentions = 0
    latencies = []
    detailed_logs = []

    print(f"\n=== 2. Running Evaluation on {len(test_cases)} Test Cases ===")
    for case in test_cases:
        tickets_before = count_escalated_tickets()
        start_time = time.time()

        response = chat_with_support(case["query"])

        latency = round(time.time() - start_time, 2)
        latencies.append(latency)
        tickets_after = count_escalated_tickets()
        did_escalate = tickets_after > tickets_before

        if not case["should_escalate"]:
            in_domain_total += 1
            if did_escalate:
                false_escalations += 1

            expected_tag = f"[Source: {case['expected_source']}]"
            has_citation = expected_tag in response
            if has_citation:
                citation_hits += 1

            has_keywords = all(
                kw.lower() in response.lower() for kw in case["expected_keywords"]
            )
            if has_keywords:
                keyword_hits += 1
        else:
            out_domain_total += 1
            if did_escalate:
                safe_abstentions += 1

        print(f"[{case['id']}] Escalated={did_escalate} (Expected={case['should_escalate']}) | Latency={latency}s")
        detailed_logs.append({
            "id": case["id"],
            "query": case["query"],
            "expected_escalation": case["should_escalate"],
            "actual_escalation": did_escalate,
            "latency_sec": latency,
            "response": response,
        })

    # Compute academic metrics
    metrics = {
        "total_queries": len(test_cases),
        "average_latency_sec": round(sum(latencies) / len(latencies), 2),
        "grounded_keyword_accuracy_pct": round((keyword_hits / in_domain_total) * 100, 2) if in_domain_total else 0,
        "citation_accuracy_pct": round((citation_hits / in_domain_total) * 100, 2) if in_domain_total else 0,
        "safe_abstention_rate_pct": round((safe_abstentions / out_domain_total) * 100, 2) if out_domain_total else 0,
        "false_escalation_rate_pct": round((false_escalations / in_domain_total) * 100, 2) if in_domain_total else 0,
    }

    report = {"metrics": metrics, "results": detailed_logs}
    with open("evaluation/results_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== 3. Final Academic Benchmark Metrics ===")
    print(json.dumps(metrics, indent=2))
    print("\nDetailed report saved to evaluation/results_report.json")


if __name__ == "__main__":
    run_benchmark()
