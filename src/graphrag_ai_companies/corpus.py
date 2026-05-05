from pathlib import Path
from typing import Any

import requests

from graphrag_ai_companies.config import CORPUS_DIR, CORPUS_MANIFEST_FILE
from graphrag_ai_companies.utils import slugify, write_json


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"


def fetch_wikipedia_article(title: str) -> dict[str, Any]:
    response = requests.get(
        WIKIPEDIA_API_URL,
        params={
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
        },
        headers={
            "User-Agent": "GraphRAG-AI-Companies/0.1 (educational project; contact: thanhthuongnlp@gmail.com)"
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    pages = payload["query"]["pages"]
    page = next(iter(pages.values()))
    extract = page.get("extract", "")
    normalized_title = page.get("title", title)
    if not extract.strip():
        raise ValueError(f"Wikipedia article '{title}' returned empty extract")
    return {
        "title": normalized_title,
        "text": extract,
        "url": f"https://en.wikipedia.org/wiki/{normalized_title.replace(' ', '_')}",
    }


def fetch_and_store_corpus(titles: list[str]) -> dict[str, Any]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for title in titles:
        article = fetch_wikipedia_article(title)
        file_name = f"{slugify(article['title'])}.txt"
        file_path = CORPUS_DIR / file_name
        file_path.write_text(article["text"], encoding="utf-8")
        records.append(
            {
                "title": article["title"],
                "path": str(file_path),
                "url": article["url"],
                "num_chars": len(article["text"]),
            }
        )
    manifest = {"count": len(records), "articles": records}
    write_json(CORPUS_MANIFEST_FILE, manifest)
    return manifest


def load_corpus_documents() -> list[dict[str, str]]:
    if not CORPUS_MANIFEST_FILE.exists():
        raise FileNotFoundError(
            "Corpus manifest does not exist. Run `fetch-corpus` first."
        )
    import json

    manifest = json.loads(CORPUS_MANIFEST_FILE.read_text(encoding="utf-8"))
    docs: list[dict[str, str]] = []
    for item in manifest["articles"]:
        path = Path(item["path"])
        docs.append(
            {
                "title": item["title"],
                "text": path.read_text(encoding="utf-8"),
                "url": item["url"],
            }
        )
    return docs
