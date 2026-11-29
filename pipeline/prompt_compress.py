"""LLMLingua-2 wrapper for few-shot GSM8K prompts.

Only the demonstrations are compressed; the test question is appended verbatim.
llmlingua is imported lazily. Method and kwargs (compress_prompt_llmlingua2, force_tokens,
force_reserve_digit, drop_consecutive) verified against the llmlingua 0.2.2 source in D0
(docs/d0_results/model_checks.json). Not yet executed: the package was not installed here.
"""
from __future__ import annotations

OPERATOR_TOKENS = ["+", "-", "*", "/", "=", "%"]
VALID_MODELS = (
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
)


class DemoCompressor:
    def __init__(self, model_name: str, device_map: str = "cpu"):
        if model_name not in VALID_MODELS:
            raise ValueError(f"unknown LLMLingua-2 model: {model_name}")
        from llmlingua import PromptCompressor  # lazy: heavy dependency
        self.model_name = model_name
        self._pc = PromptCompressor(model_name=model_name, use_llmlingua2=True, device_map=device_map)

    def compress_demos(self, demos: list[str], rate: float) -> dict:
        out = self._pc.compress_prompt_llmlingua2(
            demos,
            rate=rate,
            force_tokens=OPERATOR_TOKENS,
            force_reserve_digit=True,
            drop_consecutive=True,
        )
        return out  # caller reads compressed_prompt / origin_tokens / compressed_tokens


def build_prompt(compressed_demos: str, question: str) -> str:
    """Test question is never compressed."""
    return f"{compressed_demos}\n\nQuestion: {question}\nAnswer:"


def token_reduction_ratio(origin_tokens: int, compressed_tokens: int) -> float:
    """Fraction of demo tokens removed (0.0 = nothing removed)."""
    return 1.0 - compressed_tokens / origin_tokens if origin_tokens else 0.0
