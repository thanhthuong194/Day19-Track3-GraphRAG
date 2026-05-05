import json
from typing import Any

from openai import OpenAI

from graphrag_ai_companies.models import LLMUsage, ModelPricing


MODEL_PRICING_USD_PER_MILLION: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_million=0.15, output_per_million=0.60),
    "gpt-4.1-mini": ModelPricing(input_per_million=0.40, output_per_million=1.60),
    "text-embedding-3-small": ModelPricing(input_per_million=0.02, output_per_million=0.0),
    "text-embedding-3-large": ModelPricing(input_per_million=0.13, output_per_million=0.0),
}


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, embedding_model: str) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.embedding_model = embedding_model

    def chat_json(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], LLMUsage, float]:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM response content is empty")
        parsed = json.loads(content)
        usage = LLMUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            total_tokens=response.usage.total_tokens if response.usage else 0,
        )
        return parsed, usage, estimate_cost(self.model, usage)

    def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], int, float]:
        if not texts:
            return [], 0, 0.0
        response = self.client.embeddings.create(model=self.embedding_model, input=texts)
        embeddings = [item.embedding for item in response.data]
        total_tokens = response.usage.total_tokens if response.usage else 0
        usage = LLMUsage(prompt_tokens=total_tokens, completion_tokens=0, total_tokens=total_tokens)
        return embeddings, total_tokens, estimate_cost(self.embedding_model, usage)


def estimate_cost(model_name: str, usage: LLMUsage) -> float:
    pricing = MODEL_PRICING_USD_PER_MILLION.get(model_name)
    if pricing is None:
        return 0.0
    input_cost = usage.prompt_tokens * pricing.input_per_million / 1_000_000
    output_cost = usage.completion_tokens * pricing.output_per_million / 1_000_000
    return round(input_cost + output_cost, 8)
