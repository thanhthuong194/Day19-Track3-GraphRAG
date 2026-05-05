import json
from typing import Annotated

import typer
from rich import print

from graphrag_ai_companies.benchmark import BENCHMARK_MD, run_benchmark
from graphrag_ai_companies.config import (
    DEFAULT_WIKIPEDIA_TITLES,
    QUESTIONS_FILE,
    TRIPLES_FILE,
    ensure_directories,
    Settings,
)
from graphrag_ai_companies.corpus import fetch_and_store_corpus
from graphrag_ai_companies.graph_build import build_neo4j_graph
from graphrag_ai_companies.graphrag import answer_with_graph_rag
from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.neo4j_store import Neo4jStore
from graphrag_ai_companies.ner import extract_triples_from_corpus, save_triples
from graphrag_ai_companies.vectorrag import answer_with_vector_rag, build_vector_index


app = typer.Typer(help="GraphRAG project over AI company Wikipedia corpus.")


def _load_settings() -> Settings:
    return Settings()


def _build_llm_client(settings: Settings) -> LLMClient:
    return LLMClient(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.openai_model,
        embedding_model=settings.openai_embedding_model,
    )


def _build_neo4j_store(settings: Settings) -> Neo4jStore:
    return Neo4jStore(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )


@app.command("fetch-corpus")
def fetch_corpus(
    titles: Annotated[list[str] | None, typer.Option(help="Override wikipedia titles")] = None,
) -> None:
    ensure_directories()
    final_titles = titles if titles else DEFAULT_WIKIPEDIA_TITLES
    manifest = fetch_and_store_corpus(final_titles)
    print(
        f"[green]Fetched {manifest['count']} documents into data/corpus "
        f"(manifest saved).[/green]"
    )


@app.command("extract-entities")
def extract_entities(
    max_chunks_per_doc: Annotated[int | None, typer.Option(help="Limit chunks per article")] = None,
) -> None:
    ensure_directories()
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    triples, cost, usage = extract_triples_from_corpus(
        llm_client=llm_client,
        max_chunks_per_doc=max_chunks_per_doc,
    )
    save_triples(triples)
    print(
        f"[green]Extracted {len(triples)} triples -> {TRIPLES_FILE}[/green]\n"
        f"Tokens: {usage.total_tokens}, Cost: ${cost:.6f}"
    )


@app.command("build-graph")
def build_graph(
    clear_existing: Annotated[bool, typer.Option(help="Delete existing Neo4j graph first")] = False,
) -> None:
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    store = _build_neo4j_store(settings)
    try:
        stats = build_neo4j_graph(
            neo4j_store=store,
            llm_client=llm_client,
            clear_existing=clear_existing,
        )
    finally:
        store.close()
    print(f"[green]Neo4j graph built successfully:[/green] {json.dumps(stats, indent=2)}")


@app.command("build-vector-index")
def build_vector() -> None:
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    payload = build_vector_index(llm_client=llm_client)
    print(
        f"[green]Vector index built with {payload['num_chunks']} chunks.[/green] "
        f"Embedding cost: ${payload['embedding_cost_usd']:.6f}"
    )


@app.command("ask-graph")
def ask_graph(question: str) -> None:
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    store = _build_neo4j_store(settings)
    try:
        result = answer_with_graph_rag(
            llm_client=llm_client,
            neo4j_store=store,
            question=question,
            seed_top_k=settings.graph_seed_top_k,
            bfs_depth=settings.graph_bfs_depth,
            max_edges=settings.graph_max_edges,
        )
    finally:
        store.close()
    print(f"[bold cyan]Answer:[/bold cyan] {result.answer}")
    print(f"[bold cyan]Supporting nodes:[/bold cyan] {', '.join(result.supporting_nodes)}")
    print(f"[bold cyan]Estimated cost:[/bold cyan] ${result.cost_usd:.6f}")


@app.command("ask-vector")
def ask_vector(question: str) -> None:
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    result = answer_with_vector_rag(llm_client=llm_client, question=question, top_k=settings.vector_top_k)
    print(f"[bold magenta]Answer:[/bold magenta] {result.answer}")
    print(f"[bold magenta]Estimated cost:[/bold magenta] ${result.cost_usd:.6f}")


@app.command("benchmark")
def benchmark() -> None:
    settings = _load_settings()
    llm_client = _build_llm_client(settings)
    store = _build_neo4j_store(settings)
    try:
        payload = run_benchmark(
            llm_client=llm_client,
            neo4j_store=store,
            graph_seed_top_k=settings.graph_seed_top_k,
            graph_bfs_depth=settings.graph_bfs_depth,
            graph_max_edges=settings.graph_max_edges,
            vector_top_k=settings.vector_top_k,
        )
    finally:
        store.close()
    summary = payload["summary"]
    print(
        "[green]Benchmark completed.[/green]\n"
        f"Graph accuracy: {summary['graph_accuracy']:.4f} | "
        f"Vector accuracy: {summary['vector_accuracy']:.4f} | "
        f"Delta: {summary['accuracy_delta_pct_points']:+.2f} pp\n"
        f"Report: {BENCHMARK_MD}"
    )


@app.command("visualize-last-answer")
def visualize_last_answer() -> None:
    query = Neo4jStore.visualization_query()
    print("[bold]Paste this Cypher into Neo4j Browser:[/bold]")
    typer.echo(query)


@app.command("show-questions")
def show_questions() -> None:
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"Questions file missing: {QUESTIONS_FILE}")
    print(QUESTIONS_FILE.read_text(encoding="utf-8"))


def main() -> None:
    app()
