from graphrag_ai_companies.benchmark import render_markdown_report


def test_render_markdown_report() -> None:
    payload = {
        "summary": {
            "graph_accuracy": 0.75,
            "vector_accuracy": 0.5,
            "graph_avg_latency_sec": 1.2,
            "vector_avg_latency_sec": 0.9,
            "graph_total_cost_usd": 0.12,
            "vector_total_cost_usd": 0.1,
            "accuracy_delta_pct_points": 25.0,
            "target_plus_20pct_met": True,
        },
        "failure_modes": [{"id": "q1", "failure_mode": "Vector missed multi-hop"}],
    }
    report = render_markdown_report(payload)
    assert "# GraphRAG Benchmark Report" in report
    assert "25.00" in report
    assert "q1" in report
