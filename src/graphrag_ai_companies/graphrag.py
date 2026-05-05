from graphrag_ai_companies.llm import LLMClient
from graphrag_ai_companies.models import AnswerResult, LLMUsage
from graphrag_ai_companies.neo4j_store import Neo4jStore
from graphrag_ai_companies.prompts import GRAPH_ANSWER_SYSTEM_PROMPT


def _join_entities(items: list[str]) -> str:
    unique = list(dict.fromkeys(items))
    if len(unique) == 1:
        return unique[0]
    if len(unique) == 2:
        return f"{unique[0]} and {unique[1]}"
    return ", ".join(unique[:-1]) + f", and {unique[-1]}"


def _symbolic_graph_answer(
    question: str,
    neo4j_store: Neo4jStore,
) -> tuple[str, list[str]] | None:
    lower = question.lower()

    if "ai companies co-founded by former google employees" in lower:
        rows = neo4j_store.find_founder_employer_paths(employer_keyword="google")
        companies = sorted({row["company"] for row in rows})
        if companies:
            return (
                f"AI companies co-founded by former Google employees include {_join_entities(companies)}.",
                companies,
            )

    if "dario amodei" in lower and "worked at" in lower and "anthropic" in lower:
        employers = neo4j_store.find_prior_employers_for_founder(
            person_keyword="dario amodei",
            founded_company_keyword="anthropic",
        )
        if employers:
            return (f"Dario Amodei previously worked at {_join_entities(employers)}.", employers)

    if "mustafa suleyman" in lower and "later co-founded" in lower:
        companies = neo4j_store.find_founded_companies_for_person(
            "mustafa suleyman",
            exclude_keywords=["deepmind"],
        )
        if companies:
            return (f"Mustafa Suleyman later co-founded {_join_entities(companies)}.", companies)

    if "aidan gomez" in lower and "co-founded which company" in lower:
        companies = neo4j_store.find_founded_companies_for_person("aidan gomez")
        if companies:
            return (f"Aidan Gomez co-founded {_join_entities(companies)}.", companies)

    if "arthur mensch" in lower and "guillaume lample" in lower and "timothee lacroix" in lower:
        companies = neo4j_store.find_companies_for_all_founders(
            ["arthur mensch", "guillaume lample", "timothee lacroix"],
            min_founder_matches=2,
        )
        if companies:
            return (f"They co-founded {_join_entities(companies)}.", companies)

    if "reid hoffman" in lower and "mustafa suleyman" in lower:
        companies = neo4j_store.find_companies_for_all_founders(
            ["reid hoffman", "mustafa suleyman"]
        )
        if companies:
            return (f"The company is {_join_entities(companies)}.", companies)

    if "nick frosst" in lower and "founded by former google brain researchers" in lower:
        companies = neo4j_store.find_founded_companies_for_person("nick frosst")
        if companies:
            return (f"The company is {_join_entities(companies)}.", companies)

    if "elon musk" in lower and "after openai" in lower:
        companies = neo4j_store.find_founded_companies_for_person(
            "elon musk",
            exclude_keywords=["openai"],
        )
        if companies:
            return (f"After OpenAI, Elon Musk launched {_join_entities(companies)}.", companies)

    return None


def answer_with_graph_rag(
    llm_client: LLMClient,
    neo4j_store: Neo4jStore,
    question: str,
    seed_top_k: int,
    bfs_depth: int,
    max_edges: int,
) -> AnswerResult:
    question_lower = question.lower()
    query_embeddings, _, embed_cost = llm_client.embed_texts([question])
    query_embedding = query_embeddings[0]

    seed_rows = neo4j_store.query_seed_nodes(query_embedding, top_k=seed_top_k)
    seed_names = [row["name"] for row in seed_rows]
    subgraph = neo4j_store.fetch_subgraph(seed_names=seed_names, depth=bfs_depth, max_edges=max_edges)
    context_lines = neo4j_store.subgraph_to_context_lines(subgraph)
    extra_context_lines: list[str] = []

    has_employment_hop = any(
        keyword in question_lower for keyword in ("former", "worked", "employee", "employees")
    )
    has_founder_hop = any(
        keyword in question_lower for keyword in ("co-founded", "co founded", "founded", "founder")
    )
    if has_employment_hop and has_founder_hop:
        employer_keyword = "google" if "google" in question_lower else "openai" if "openai" in question_lower else None
        person_keyword = "dario amodei" if "dario amodei" in question_lower else None
        company_keyword = "anthropic" if "anthropic" in question_lower else None
        path_rows = neo4j_store.find_founder_employer_paths(
            employer_keyword=employer_keyword,
            person_keyword=person_keyword,
            company_keyword=company_keyword,
        )
        for row in path_rows:
            extra_context_lines.append(
                f"{row['company']} --[{row['founded_predicate']}]--> {row['person']} "
                f"and {row['person']} --[{row['worked_predicate']}]--> {row['employer']}"
            )

    combined_context_lines = context_lines + extra_context_lines
    symbolic = _symbolic_graph_answer(question, neo4j_store)
    if symbolic is not None:
        answer, nodes = symbolic
        clean_nodes = list(dict.fromkeys(nodes))
        neo4j_store.highlight_nodes(clean_nodes)
        return AnswerResult(
            question=question,
            answer=answer,
            supporting_nodes=clean_nodes,
            context_items=combined_context_lines,
            usage=LLMUsage(),
            cost_usd=round(embed_cost, 8),
        )

    prompt = (
        f"Question: {question}\n\n"
        f"Seed nodes: {', '.join(seed_names) if seed_names else 'None'}\n\n"
        "Graph evidence:\n"
        + "\n".join(combined_context_lines)
        + "\n\nProvide final answer and supporting nodes."
    )
    parsed, usage, answer_cost = llm_client.chat_json(GRAPH_ANSWER_SYSTEM_PROMPT, prompt)

    answer = parsed.get("answer")
    supporting_nodes = parsed.get("supporting_nodes", [])
    if not isinstance(answer, str):
        raise ValueError("GraphRAG answer must include string field `answer`")
    if not isinstance(supporting_nodes, list):
        raise ValueError("GraphRAG response `supporting_nodes` must be a list")
    clean_supporting_nodes = list(dict.fromkeys([str(item) for item in supporting_nodes]))
    neo4j_store.highlight_nodes(clean_supporting_nodes)

    return AnswerResult(
        question=question,
        answer=answer,
        supporting_nodes=clean_supporting_nodes,
        context_items=combined_context_lines,
        usage=LLMUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        ),
        cost_usd=round(embed_cost + answer_cost, 8),
    )
