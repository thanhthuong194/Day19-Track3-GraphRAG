from graphrag_ai_companies.config import TRIPLES_FILE
from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.models import Triple
from graphrag_ai_companies.neo4j_store import Neo4jStore
from graphrag_ai_companies.utils import read_jsonl


def load_triples() -> list[Triple]:
    if not TRIPLES_FILE.exists():
        raise FileNotFoundError("Triples file missing. Run `extract-entities` first.")
    rows = read_jsonl(TRIPLES_FILE)
    return [Triple.model_validate(row) for row in rows]


def build_neo4j_graph(
    neo4j_store: Neo4jStore,
    llm_client: LLMClient,
    clear_existing: bool = False,
    batch_size: int = 24,
) -> dict[str, float | int]:
    triples = load_triples()
    if clear_existing:
        neo4j_store.clear_graph()
    neo4j_store.upsert_triples(triples)

    profiles = neo4j_store.build_node_profiles()
    if not profiles:
        raise ValueError("No nodes found after loading triples.")

    first_vectors, first_tokens, first_cost = llm_client.embed_texts([profiles[0]["profile_text"]])
    embedding_dimensions = len(first_vectors[0])
    neo4j_store.ensure_schema(embedding_dimensions=embedding_dimensions)
    neo4j_store.set_node_embedding(profiles[0]["name"], first_vectors[0])

    total_tokens = first_tokens
    total_cost = first_cost
    remaining = profiles[1:]
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        vectors, batch_tokens, batch_cost = llm_client.embed_texts(
            [item["profile_text"] for item in batch]
        )
        total_tokens += batch_tokens
        total_cost += batch_cost
        for item, vector in zip(batch, vectors, strict=True):
            neo4j_store.set_node_embedding(item["name"], vector)

    return {
        "num_triples": len(triples),
        "num_nodes": len(profiles),
        "embedding_dimensions": embedding_dimensions,
        "embedding_tokens": total_tokens,
        "embedding_cost_usd": round(total_cost, 8),
    }
