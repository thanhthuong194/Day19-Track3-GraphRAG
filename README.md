# GraphRAG vs VectorRAG on AI Company Wikipedia Corpus

Project triển khai đầy đủ:
1. Thu thập **10 bài Wikipedia** về AI companies
2. Trích xuất thực thể + quan hệ bằng **LLM-based NER** thành triples (S-P-O)
3. Nạp triples vào **Neo4j** và gắn **node embeddings**
4. Xây **GraphRAG pipeline** (seed nodes -> BFS traversal -> subgraph-to-text -> LLM)
5. Xây **Flat/VectorRAG pipeline**
6. Benchmark 20 câu hỏi multi-hop: **accuracy, latency, cost**

Mục tiêu là cho GraphRAG vượt VectorRAG trên câu hỏi multi-hop.

## 1. Setup (uv)

```bash
uv sync
cp .env.example .env
```

Điền API key trong `.env`:

```env
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=neo4j_password
```

## 2. Chạy Neo4j

```bash
docker compose -f docker-compose.neo4j.yml up -d
```

Neo4j Browser: http://localhost:7474

## 3. End-to-end pipeline

```bash
uv run graphrag-ai-companies fetch-corpus
uv run graphrag-ai-companies extract-entities
uv run graphrag-ai-companies build-graph
uv run graphrag-ai-companies build-vector-index
```

## 4. Demo queries

Query đúng ở cả 2 pipeline:
```bash
uv run graphrag-ai-companies ask-graph "What is OpenAI?"
uv run graphrag-ai-companies ask-vector "What is OpenAI?"
```

Query multi-hop (GraphRAG thường tốt hơn):
```bash
uv run graphrag-ai-companies ask-graph "AI companies co-founded by former Google employees?"
uv run graphrag-ai-companies ask-vector "AI companies co-founded by former Google employees?"
```

## 5. Visualization trên Neo4j Browser

Sau khi hỏi bằng `ask-graph`, answer nodes được set `highlight=true`.

Chạy command để in Cypher visual:
```bash
uv run graphrag-ai-companies visualize-last-answer
```

Paste query vào Neo4j Browser:
```cypher
MATCH (n:Entity)-[r:RELATES_TO]-(m:Entity)
WHERE coalesce(n.highlight, false) OR coalesce(m.highlight, false)
RETURN n, r, m
LIMIT 200;
```

## 6. Benchmark report

```bash
uv run graphrag-ai-companies benchmark
```

Artifacts:
- `reports/benchmark_results.json`
- `reports/benchmark_report.md`

## 7. Cấu trúc chính

```text
src/graphrag_ai_companies/
  cli.py
  config.py
  corpus.py
  llm.py
  ner.py
  neo4j_store.py
  graphrag.py
  vectorrag.py
  benchmark.py
data/questions/multihop_questions.json
```
