from graphrag_ai_companies.config import TRIPLES_FILE
from graphrag_ai_companies.corpus import load_corpus_documents
from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.models import LLMUsage, Triple, as_json_dict
from graphrag_ai_companies.prompts import TRIPLE_EXTRACTION_SYSTEM_PROMPT, build_triple_user_prompt
from graphrag_ai_companies.utils import chunk_text, write_jsonl


def extract_triples_from_corpus(
    llm_client: LLMClient,
    chunk_size: int = 1800,
    overlap: int = 300,
    max_chunks_per_doc: int | None = None,
) -> tuple[list[Triple], float, LLMUsage]:
    documents = load_corpus_documents()
    triples: list[Triple] = []
    seen: set[tuple[str, str, str, str, int]] = set()
    total_cost = 0.0
    usage = LLMUsage()

    for doc in documents:
        chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        if max_chunks_per_doc is not None:
            chunks = chunks[:max_chunks_per_doc]
        for chunk_id, chunk in enumerate(chunks, start=1):
            user_prompt = build_triple_user_prompt(doc["title"], chunk_id, chunk)
            parsed, item_usage, item_cost = llm_client.chat_json(
                TRIPLE_EXTRACTION_SYSTEM_PROMPT,
                user_prompt,
            )
            usage.prompt_tokens += item_usage.prompt_tokens
            usage.completion_tokens += item_usage.completion_tokens
            usage.total_tokens += item_usage.total_tokens
            total_cost += item_cost

            extracted = parsed.get("triples")
            if extracted is None:
                raise ValueError("Extractor response missing `triples` field")
            for raw_triple in extracted:
                triple = Triple(
                    subject=raw_triple["subject"],
                    predicate=raw_triple["predicate"],
                    object=raw_triple["object"],
                    subject_type=raw_triple.get("subject_type", "Unknown"),
                    object_type=raw_triple.get("object_type", "Unknown"),
                    evidence=raw_triple["evidence"],
                    source_doc=doc["title"],
                    chunk_id=chunk_id,
                )
                key = (
                    triple.subject.lower(),
                    triple.predicate.lower(),
                    triple.object.lower(),
                    triple.source_doc.lower(),
                    triple.chunk_id,
                )
                if key in seen:
                    continue
                seen.add(key)
                triples.append(triple)
    return triples, round(total_cost, 8), usage


def save_triples(triples: list[Triple]) -> None:
    rows = [as_json_dict(triple) for triple in triples]
    write_jsonl(TRIPLES_FILE, rows)
