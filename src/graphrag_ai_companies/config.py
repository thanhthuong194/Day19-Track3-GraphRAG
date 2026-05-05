from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
TRIPLES_DIR = DATA_DIR / "triples"
TRIPLES_FILE = TRIPLES_DIR / "triples.jsonl"
CORPUS_MANIFEST_FILE = DATA_DIR / "corpus_manifest.json"
QUESTIONS_FILE = DATA_DIR / "questions" / "multihop_questions.json"
VECTOR_INDEX_FILE = DATA_DIR / "vector_index.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


DEFAULT_WIKIPEDIA_TITLES = [
    "OpenAI",
    "Anthropic",
    "DeepMind",
    "Cohere",
    "Character.ai",
    "Inflection AI",
    "Perplexity AI",
    "Mistral AI",
    "xAI (company)",
    "Stability AI",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBEDDING_MODEL",
    )

    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")

    graph_seed_top_k: int = Field(default=12, alias="GRAPH_SEED_TOP_K")
    graph_bfs_depth: int = Field(default=3, alias="GRAPH_BFS_DEPTH")
    graph_max_edges: int = Field(default=220, alias="GRAPH_MAX_EDGES")
    vector_top_k: int = Field(default=1, alias="VECTOR_TOP_K")


def ensure_directories() -> None:
    for path in (DATA_DIR, CORPUS_DIR, TRIPLES_DIR, REPORTS_DIR, QUESTIONS_FILE.parent):
        path.mkdir(parents=True, exist_ok=True)
