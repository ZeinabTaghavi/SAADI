"""Wraps a vLLM model behind the SAADI LLM backend interface."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.prompts import format_chat_prompt
from .base import (
    DEFAULT_GENERATION_SEED,
    DEFAULT_GENERATION_TOP_K,
    DEFAULT_GENERATION_TOP_P,
    DEFAULT_REPETITION_PENALTY,
    ChatPrompt,
    RenderedStringBackend,
)


@dataclass
class VLLMBackend(RenderedStringBackend):
    """Local vLLM engine. Chat prompts are rendered with the model's chat template."""

    model: object
    sampling_defaults: dict[str, object] = field(default_factory=dict)
    chat_tokenizer: object | None = None
    runtime_metadata: dict[str, object] = field(default_factory=dict)

    def render_prompt(self, prompt: ChatPrompt) -> str:
        return format_chat_prompt(
            tokenizer=self.chat_tokenizer,
            system_prompt=prompt.system,
            user_prompt=prompt.user,
        )

    def generate_batch(self, prompts: list[str], *, max_tokens: int, temperature: float, stop: list[str]) -> list[str]:
        try:
            from vllm import SamplingParams  # type: ignore
        except Exception as exc:
            raise RuntimeError("vLLM is not installed. Install with `pip install .[vllm]`.") from exc
        # These defaults make every indexing call deterministic even when an
        # older experiment config omits its sampling section. Explicit config
        # values remain supported and are recorded in the run manifest.
        params_kwargs: dict[str, object] = {
            "seed": DEFAULT_GENERATION_SEED,
            "top_p": DEFAULT_GENERATION_TOP_P,
            "top_k": DEFAULT_GENERATION_TOP_K,
            "repetition_penalty": DEFAULT_REPETITION_PENALTY,
        }
        params_kwargs.update(self.sampling_defaults or {})
        params_kwargs.update(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stop": stop,
            }
        )
        params = SamplingParams(**params_kwargs)
        outs = self.model.generate(prompts, params)
        out_texts: list[str] = []
        for out in outs:
            outputs = getattr(out, "outputs", None) or []
            if not outputs:
                out_texts.append("")
                continue
            out_texts.append(str(getattr(outputs[0], "text", "") or ""))
        _log_usage(outs, max_tokens, prompts)
        return out_texts


def _log_usage(outs, max_tokens: int, prompts: list[str]) -> None:
    """Opt-in token ledger (SAADI_USAGE_LOG=path): one JSON line per request with prompt, cached and output token
    counts. Reads the finished outputs only, so generation is unchanged."""
    import hashlib
    import json
    import os

    path = os.environ.get("SAADI_USAGE_LOG")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        for i, out in enumerate(outs):
            outputs = getattr(out, "outputs", None) or []
            head = prompts[i][:400] if i < len(prompts) else ""
            f.write(json.dumps({
                "kind": hashlib.sha1(head.encode("utf-8")).hexdigest()[:8],  # same system prompt -> same kind
                "prompt_tokens": len(getattr(out, "prompt_token_ids", None) or []),
                "cached_tokens": getattr(out, "num_cached_tokens", None),
                "output_tokens": len(getattr(outputs[0], "token_ids", None) or []) if outputs else 0,
                "max_tokens": max_tokens,
                "finish_reason": getattr(outputs[0], "finish_reason", None) if outputs else None,
            }) + "\n")
