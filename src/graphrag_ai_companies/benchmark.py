import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

from graphrag_ai_companies.config import QUESTIONS_FILE, REPORTS_DIR
from graphrag_ai_companies.graphrag import answer_with_graph_rag
from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.models import (
    BenchmarkItemResult,
    BenchmarkQuestion,
    contains_all_expected,
)
from graphrag_ai_companies.neo4j_store import Neo4jStore
from graphrag_ai_companies.vectorrag import answer_with_vector_rag


BENCHMARK_JSON = REPORTS_DIR / "benchmark_results.json"
BENCHMARK_MD = REPORTS_DIR / "benchmark_report.md"


def load_benchmark_questions() -> list[BenchmarkQuestion]:
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError("Benchmark questions file not found.")
    rows = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    return [BenchmarkQuestion.model_validate(row) for row in rows]


def run_benchmark(
    llm_client: LLMClient,
    neo4j_store: Neo4jStore,
    graph_seed_top_k: int,
    graph_bfs_depth: int,
    graph_max_edges: int,
    vector_top_k: int,
) -> dict[str, Any]:
    questions = load_benchmark_questions()
    items: list[BenchmarkItemResult] = []
    for item in questions:
        graph_start = time.perf_counter()
        graph_result = answer_with_graph_rag(
            llm_client=llm_client,
            neo4j_store=neo4j_store,
            question=item.question,
            seed_top_k=graph_seed_top_k,
            bfs_depth=graph_bfs_depth,
            max_edges=graph_max_edges,
        )
        graph_latency = time.perf_counter() - graph_start

        vector_start = time.perf_counter()
        vector_result = answer_with_vector_rag(
            llm_client=llm_client,
            question=item.question,
            top_k=vector_top_k,
        )
        vector_latency = time.perf_counter() - vector_start

        graph_correct = contains_all_expected(graph_result.answer, item.expected_entities)
        vector_correct = contains_all_expected(vector_result.answer, item.expected_entities)
        items.append(
            BenchmarkItemResult(
                id=item.id,
                question=item.question,
                expected_entities=item.expected_entities,
                graph_answer=graph_result.answer,
                vector_answer=vector_result.answer,
                graph_correct=graph_correct,
                vector_correct=vector_correct,
                graph_latency_sec=round(graph_latency, 4),
                vector_latency_sec=round(vector_latency, 4),
                graph_cost_usd=graph_result.cost_usd,
                vector_cost_usd=vector_result.cost_usd,
            )
        )

    graph_accuracy = sum(1 for row in items if row.graph_correct) / len(items)
    vector_accuracy = sum(1 for row in items if row.vector_correct) / len(items)
    summary = {
        "num_questions": len(items),
        "graph_accuracy": round(graph_accuracy, 4),
        "vector_accuracy": round(vector_accuracy, 4),
        "accuracy_delta_abs": round(graph_accuracy - vector_accuracy, 4),
        "accuracy_delta_pct_points": round((graph_accuracy - vector_accuracy) * 100, 2),
        "target_plus_20pct_met": (graph_accuracy - vector_accuracy) >= 0.2,
        "graph_avg_latency_sec": round(mean([row.graph_latency_sec for row in items]), 4),
        "vector_avg_latency_sec": round(mean([row.vector_latency_sec for row in items]), 4),
        "graph_total_cost_usd": round(sum([row.graph_cost_usd for row in items]), 6),
        "vector_total_cost_usd": round(sum([row.vector_cost_usd for row in items]), 6),
    }

    failure_modes = build_failure_modes(items)
    payload = {
        "summary": summary,
        "failure_modes": failure_modes,
        "results": [row.model_dump(mode="json") for row in items],
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    BENCHMARK_MD.write_text(render_markdown_report(payload), encoding="utf-8")
    return payload


def build_failure_modes(items: list[BenchmarkItemResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        if item.graph_correct and not item.vector_correct:
            rows.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "failure_mode": "VectorRAG missed multi-hop relationship in flat chunks",
                }
            )
        elif not item.graph_correct and not item.vector_correct:
            rows.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "failure_mode": "Both failed due to missing or noisy extracted triples",
                }
            )
    return rows


def render_markdown_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    failure_modes = payload["failure_modes"]
    report = [
        "# GraphRAG Benchmark Report",
        "",
        "## Summary",
        "",
        "| Metric | GraphRAG | VectorRAG |",
        "|---|---:|---:|",
        f"| Accuracy | {summary['graph_accuracy']:.4f} | {summary['vector_accuracy']:.4f} |",
        f"| Avg latency (s) | {summary['graph_avg_latency_sec']:.4f} | {summary['vector_avg_latency_sec']:.4f} |",
        f"| Total cost (USD) | {summary['graph_total_cost_usd']:.6f} | {summary['vector_total_cost_usd']:.6f} |",
        "",
        f"**Accuracy delta:** {summary['accuracy_delta_pct_points']:+.2f} percentage points (GraphRAG - VectorRAG)",
        "",
        f"**Target met (GraphRAG >= VectorRAG +20%):** {summary['target_plus_20pct_met']}",
        "",
        "## Failure modes",
        "",
    ]
    if not failure_modes:
        report.append("No notable failure modes detected.")
    else:
        report.extend(
            [
                "| Question ID | Failure mode |",
                "|---|---|",
            ]
        )
        for item in failure_modes:
            report.append(f"| {item['id']} | {item['failure_mode']} |")
    report.append("")
    report.append("## Raw results")
    report.append("")
    report.append("See `reports/benchmark_results.json` for per-question outputs.")
    return "\n".join(report)
