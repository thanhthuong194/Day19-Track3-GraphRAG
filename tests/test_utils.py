from graphrag_ai_companies.models import contains_all_expected
from graphrag_ai_companies.utils import chunk_text, slugify


def test_slugify() -> None:
    assert slugify("Character.ai") == "character_ai"
    assert slugify("  OpenAI  ") == "openai"


def test_chunk_text_non_empty() -> None:
    text = "a " * 3000
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    assert len(chunks) >= 3
    assert all(chunk for chunk in chunks)


def test_contains_all_expected() -> None:
    answer = "Companies include OpenAI, Cohere, and Character.ai."
    assert contains_all_expected(answer, ["OpenAI", "Cohere", "Character.ai"])
    assert not contains_all_expected(answer, ["OpenAI", "Anthropic"])
