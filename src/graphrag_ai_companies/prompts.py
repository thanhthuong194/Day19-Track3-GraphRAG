TRIPLE_EXTRACTION_SYSTEM_PROMPT = """You are an information extraction engine.
Extract knowledge graph triples from text about AI companies.
Rules:
1) Return strict JSON only:
{
  "triples": [
    {
      "subject": "...",
      "subject_type": "Company|Person|Organization|Product|Location|Other",
      "predicate": "...",
      "object": "...",
      "object_type": "Company|Person|Organization|Product|Location|Other",
      "evidence": "short direct quote"
    }
  ]
}
2) Keep predicates concise and factual (e.g., "co_founded_by", "worked_at", "acquired_by").
3) Prefer relations useful for multi-hop reasoning about company founders, employment history, acquisitions, and partnerships.
4) Do not invent facts. Omit uncertain triples.
"""


def build_triple_user_prompt(source_title: str, chunk_id: int, content: str) -> str:
    return (
        f"Source title: {source_title}\n"
        f"Chunk id: {chunk_id}\n\n"
        "Extract triples from the following text:\n"
        f"{content}"
    )


GRAPH_ANSWER_SYSTEM_PROMPT = """You are a GraphRAG QA assistant.
Use ONLY provided graph evidence to answer.
Return strict JSON:
{
  "answer": "...",
  "supporting_nodes": ["Entity A", "Entity B"]
}
If evidence is insufficient, answer exactly:
"I don't have enough evidence in the graph context to answer confidently."
"""


VECTOR_ANSWER_SYSTEM_PROMPT = """You are a VectorRAG QA assistant.
Use ONLY provided text context to answer.
Always provide a direct answer with concrete entity names.
Return strict JSON:
{
  "answer": "..."
}
"""
