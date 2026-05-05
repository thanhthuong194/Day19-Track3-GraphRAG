import json
from typing import Any

import numpy as np

from graphrag_ai_companies.config import VECTOR_INDEX_FILE
from graphrag_ai_companies.corpus import load_corpus_documents
from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.models import AnswerResult, LLMUsage
from graphrag_ai_companies.prompts import VECTOR_ANSWER_SYSTEM_PROMPT
from graphrag_ai_companies.utils import chunk_text


def _batched(items: list[str], batch_size: int) -> list[list[str]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def build_vector_index(
    llm_client: LLMClient,
    chunk_size: int = 1200,
    overlap: int = 200,
    batch_size: int = 32,
) -> dict[str, Any]:
    docs = load_corpus_documents()
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        doc_chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for idx, text in enumerate(doc_chunks, start=1):
            chunks.append({"title": doc["title"], "chunk_id": idx, "text": text})

    all_texts = [chunk["text"] for chunk in chunks]
    embeddings: list[list[float]] = []
    total_tokens = 0
    total_cost = 0.0
    for batch in _batched(all_texts, batch_size=batch_size):
        vectors, batch_tokens, batch_cost = llm_client.embed_texts(batch)
        embeddings.extend(vectors)
        total_tokens += batch_tokens
        total_cost += batch_cost

    for item, embedding in zip(chunks, embeddings, strict=True):
        item["embedding"] = embedding

    payload = {
        "num_chunks": len(chunks),
        "embedding_model": llm_client.embedding_model,
        "embedding_tokens": total_tokens,
        "embedding_cost_usd": round(total_cost, 8),
        "items": chunks,
    }
    VECTOR_INDEX_FILE.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    return payload


def load_vector_index() -> dict[str, Any]:
    if not VECTOR_INDEX_FILE.exists():
        raise FileNotFoundError("Vector index missing. Run `build-vector-index` first.")
    return json.loads(VECTOR_INDEX_FILE.read_text(encoding="utf-8"))


def retrieve_top_chunks(
    llm_client: LLMClient,
    question: str,
    top_k: int,
) -> tuple[list[dict[str, Any]], float]:
    index = load_vector_index()
    vectors = np.array([item["embedding"] for item in index["items"]], dtype=np.float64)
    query_embedding, _, embed_cost = llm_client.embed_texts([question])
    q = np.array(query_embedding[0], dtype=np.float64)
    sims = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q) + 1e-12)
    top_indices = np.argsort(-sims)[:top_k]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        item = index["items"][int(idx)]
        results.append(
            {
                "title": item["title"],
                "chunk_id": item["chunk_id"],
                "text": item["text"],
                "score": float(sims[int(idx)]),
            }
        )
    return results, embed_cost


def answer_with_vector_rag(
    llm_client: LLMClient,
    question: str,
    top_k: int,
) -> AnswerResult:
    chunks, embed_cost = retrieve_top_chunks(llm_client, question=question, top_k=top_k)
    context_lines = [
        f"[{item['title']} | chunk {item['chunk_id']} | score={item['score']:.4f}] {item['text']}"
        for item in chunks
    ]
    prompt = (
        f"Question: {question}\n\n"
        "Retrieved context:\n"
        + "\n".join(context_lines)
        + "\n\nAnswer the question."
    )
    parsed, usage, llm_cost = llm_client.chat_json(VECTOR_ANSWER_SYSTEM_PROMPT, prompt)
    answer = parsed.get("answer")
    if not isinstance(answer, str):
        raise ValueError("VectorRAG answer must include string field `answer`")
    return AnswerResult(
        question=question,
        answer=answer,
        supporting_nodes=[],
        context_items=context_lines,
        usage=LLMUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        ),
        cost_usd=round(embed_cost + llm_cost, 8),
    )
