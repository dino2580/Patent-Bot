from __future__ import annotations

MODEL_PRICES_PER_1M = {
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
}


def estimate_openai_cost_usd(model: str, *, input_tokens: int, output_tokens: int) -> float:
    prices = MODEL_PRICES_PER_1M.get(model, MODEL_PRICES_PER_1M["gpt-5-nano"])
    cost = (
        (input_tokens / 1_000_000) * prices["input"]
        + (output_tokens / 1_000_000) * prices["output"]
    )
    return round(cost, 6)
