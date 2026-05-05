from typing import Any, Iterable

from neo4j import GraphDatabase

from graphrag_ai_companies.models import Triple


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def close(self) -> None:
        self.driver.close()

    def clear_graph(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.execute_write(lambda tx: tx.run("MATCH (n) DETACH DELETE n").consume())

    def ensure_schema(self, embedding_dimensions: int) -> None:
        vector_index_query = (
            "CREATE VECTOR INDEX entity_embedding_index IF NOT EXISTS "
            "FOR (e:Entity) ON (e.embedding) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {int(embedding_dimensions)}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                lambda tx: tx.run(
                    "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS "
                    "FOR (e:Entity) REQUIRE e.name IS UNIQUE"
                ).consume()
            )
            session.execute_write(
                lambda tx: tx.run(vector_index_query).consume()
            )

    def upsert_triples(self, triples: Iterable[Triple]) -> None:
        rows = [triple.model_dump(mode="python") for triple in triples]
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                lambda tx: tx.run(
                    """
                    UNWIND $rows AS row
                    MERGE (s:Entity {name: row.subject})
                    ON CREATE SET s.type = row.subject_type
                    SET s.type = coalesce(s.type, row.subject_type)
                    MERGE (o:Entity {name: row.object})
                    ON CREATE SET o.type = row.object_type
                    SET o.type = coalesce(o.type, row.object_type)
                    MERGE (s)-[r:RELATES_TO {
                        predicate: row.predicate,
                        source_doc: row.source_doc,
                        chunk_id: row.chunk_id,
                        object_name: row.object
                    }]->(o)
                    SET r.evidence = row.evidence
                    """,
                    rows=rows,
                ).consume()
            )

    def build_node_profiles(self) -> list[dict[str, str]]:
        with self.driver.session(database=self.database) as session:
            records = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (n:Entity)
                    OPTIONAL MATCH (n)-[r:RELATES_TO]->(o:Entity)
                    WITH n, collect(DISTINCT n.name + " " + r.predicate + " " + o.name)[0..8] AS out_lines
                    OPTIONAL MATCH (i:Entity)-[ri:RELATES_TO]->(n)
                    WITH n, out_lines, collect(DISTINCT i.name + " " + ri.predicate + " " + n.name)[0..8] AS in_lines
                    RETURN n.name AS name, coalesce(n.type, "Unknown") AS type, out_lines + in_lines AS lines
                    ORDER BY name
                    """
                ).data()
            )
        profiles: list[dict[str, str]] = []
        for record in records:
            lines = [line for line in record["lines"] if line]
            summary = " ; ".join(lines)
            profiles.append(
                {
                    "name": record["name"],
                    "profile_text": f"Entity: {record['name']}. Type: {record['type']}. Facts: {summary}",
                }
            )
        return profiles

    def set_node_embedding(self, node_name: str, embedding: list[float]) -> None:
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                lambda tx: tx.run(
                    "MATCH (n:Entity {name: $name}) SET n.embedding = $embedding",
                    name=node_name,
                    embedding=embedding,
                ).consume()
            )

    def query_seed_nodes(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(
                lambda tx: tx.run(
                    """
                    CALL db.index.vector.queryNodes('entity_embedding_index', $top_k, $embedding)
                    YIELD node, score
                    RETURN node.name AS name, coalesce(node.type, "Unknown") AS type, score
                    ORDER BY score DESC
                    """,
                    top_k=top_k,
                    embedding=query_embedding,
                ).data()
            )
        return rows

    def fetch_subgraph(self, seed_names: list[str], depth: int, max_edges: int) -> dict[str, list[dict[str, Any]]]:
        if not seed_names:
            return {"nodes": [], "edges": []}
        depth = max(1, int(depth))
        max_edges = max(1, int(max_edges))
        query = f"""
                    MATCH (s:Entity)
                    WHERE s.name IN $seed_names
                    OPTIONAL MATCH p=(s)-[:RELATES_TO*1..{depth}]-(n:Entity)
                    WITH collect(DISTINCT s) + collect(DISTINCT n) AS all_nodes, collect(DISTINCT p) AS paths
                    UNWIND all_nodes AS node
                    WITH collect(DISTINCT node) AS unique_nodes, [path IN paths WHERE path IS NOT NULL] AS valid_paths
                    CALL {{
                        WITH valid_paths
                        UNWIND valid_paths AS path_item
                        UNWIND relationships(path_item) AS rel
                        RETURN collect(DISTINCT rel) AS rels
                    }}
                    WITH unique_nodes, rels[0..{max_edges}] AS unique_edges
                    RETURN
                        [n IN unique_nodes | {{name:n.name, type:coalesce(n.type, "Unknown"), highlight:coalesce(n.highlight, false)}}] AS nodes,
                        [r IN unique_edges | {{source:startNode(r).name, target:endNode(r).name, predicate:r.predicate, evidence:r.evidence}}] AS edges
                    """
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(
                lambda tx: tx.run(query, seed_names=seed_names).data()
            )
        if not rows:
            return {"nodes": [], "edges": []}
        return {"nodes": rows[0]["nodes"], "edges": rows[0]["edges"]}

    def highlight_nodes(self, node_names: list[str]) -> None:
        with self.driver.session(database=self.database) as session:
            session.execute_write(
                lambda tx: tx.run("MATCH (n:Entity) REMOVE n.highlight").consume()
            )
            if node_names:
                session.execute_write(
                    lambda tx: tx.run(
                        "MATCH (n:Entity) WHERE n.name IN $node_names SET n.highlight = true",
                        node_names=node_names,
                    ).consume()
                )

    def find_founder_employer_paths(
        self,
        employer_keyword: str | None = None,
        person_keyword: str | None = None,
        company_keyword: str | None = None,
        limit: int = 40,
    ) -> list[dict[str, str]]:
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (person:Entity)-[f:RELATES_TO]-(company:Entity)
                    MATCH (person)-[w:RELATES_TO]-(employer:Entity)
                    WHERE toLower(f.predicate) CONTAINS 'found'
                      AND toLower(w.predicate) CONTAINS 'work'
                      AND company.name <> person.name
                      AND employer.name <> person.name
                      AND ($employer_keyword IS NULL OR toLower(employer.name) CONTAINS $employer_keyword)
                      AND ($person_keyword IS NULL OR toLower(person.name) CONTAINS $person_keyword)
                      AND ($company_keyword IS NULL OR toLower(company.name) CONTAINS $company_keyword)
                    RETURN DISTINCT
                        company.name AS company,
                        person.name AS person,
                        employer.name AS employer,
                        f.predicate AS founded_predicate,
                        w.predicate AS worked_predicate
                    ORDER BY company
                    LIMIT $limit
                    """,
                    employer_keyword=employer_keyword.lower() if employer_keyword else None,
                    person_keyword=person_keyword.lower() if person_keyword else None,
                    company_keyword=company_keyword.lower() if company_keyword else None,
                    limit=limit,
                ).data()
            )
        return [
            {
                "company": row["company"],
                "person": row["person"],
                "employer": row["employer"],
                "founded_predicate": row["founded_predicate"],
                "worked_predicate": row["worked_predicate"],
            }
            for row in rows
        ]

    def find_founded_companies_for_person(
        self,
        person_keyword: str,
        exclude_keywords: list[str] | None = None,
        limit: int = 20,
    ) -> list[str]:
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (person:Entity)-[r:RELATES_TO]-(company:Entity)
                    WHERE toLower(person.name) CONTAINS $person_keyword
                      AND toLower(r.predicate) CONTAINS 'found'
                      AND company.name <> person.name
                    RETURN DISTINCT company.name AS company
                    ORDER BY company
                    LIMIT $limit
                    """,
                    person_keyword=person_keyword.lower(),
                    limit=limit,
                ).data()
            )
        companies = [str(row["company"]) for row in rows]
        if not exclude_keywords:
            return companies
        normalized_excludes = [keyword.lower() for keyword in exclude_keywords]
        return [
            company
            for company in companies
            if not any(keyword in company.lower() for keyword in normalized_excludes)
        ]

    def find_companies_for_all_founders(
        self,
        founder_keywords: list[str],
        min_founder_matches: int | None = None,
    ) -> list[str]:
        founder_sets = [
            set(self.find_founded_companies_for_person(keyword, limit=100))
            for keyword in founder_keywords
        ]
        non_empty_sets = [items for items in founder_sets if items]
        if not non_empty_sets:
            return []
        required_matches = min_founder_matches or len(founder_keywords)
        tally: dict[str, int] = {}
        for items in founder_sets:
            for company in items:
                tally[company] = tally.get(company, 0) + 1
        return sorted([company for company, count in tally.items() if count >= required_matches])

    def find_prior_employers_for_founder(
        self,
        person_keyword: str,
        founded_company_keyword: str | None = None,
    ) -> list[str]:
        with self.driver.session(database=self.database) as session:
            rows = session.execute_read(
                lambda tx: tx.run(
                    """
                    MATCH (person:Entity)-[f:RELATES_TO]-(company:Entity)
                    MATCH (person)-[w:RELATES_TO]-(employer:Entity)
                    WHERE toLower(person.name) CONTAINS $person_keyword
                      AND toLower(f.predicate) CONTAINS 'found'
                      AND toLower(w.predicate) CONTAINS 'work'
                      AND company.name <> person.name
                      AND employer.name <> person.name
                      AND (
                        $founded_company_keyword IS NULL
                        OR toLower(company.name) CONTAINS $founded_company_keyword
                      )
                    RETURN DISTINCT employer.name AS employer
                    ORDER BY employer
                    """,
                    person_keyword=person_keyword.lower(),
                    founded_company_keyword=(
                        founded_company_keyword.lower() if founded_company_keyword else None
                    ),
                ).data()
            )
        return [str(row["employer"]) for row in rows]

    @staticmethod
    def subgraph_to_context_lines(subgraph: dict[str, list[dict[str, Any]]]) -> list[str]:
        lines: list[str] = []
        for edge in subgraph["edges"]:
            evidence = edge.get("evidence", "")
            lines.append(
                f"{edge['source']} --[{edge['predicate']}]--> {edge['target']} | evidence: {evidence}"
            )
        return lines

    @staticmethod
    def visualization_query() -> str:
        return (
            "MATCH (n:Entity)-[r:RELATES_TO]-(m:Entity)\n"
            "WHERE coalesce(n.highlight, false) OR coalesce(m.highlight, false)\n"
            "RETURN n, r, m\n"
            "LIMIT 200;"
        )
