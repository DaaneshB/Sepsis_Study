"""The model panel: open-weight models, each pinned to one Hugging Face commit."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelSpec:
    """One model in the panel.

    `revision` is a Hugging Face commit hash. Weights can change when a model page is
    updated, so real runs refuse a model without one unless `allow_unpinned` is set.
    """

    key: str
    hf_id: str | None
    revision: str | None
    max_context_tokens: int
    quant: str = "4bit"
    role: str = "comparison"
    tier: str = "added"  # "base" models run first
    chat_template_kwargs: dict = field(default_factory=dict)
    keep_special_tokens: bool = False  # reasoning models: the parser needs channel markers
    answer_prefill: bool = True  # off for reasoning models, which must think first
    note: str = ""

    def is_pinned(self) -> bool:
        return bool(self.hf_id) and bool(self.revision)

    def identity(self) -> dict:
        """The fields that change a model's output. They are part of the config hash."""
        return {
            "key": self.key,
            "hf_id": self.hf_id,
            "revision": self.revision,
            "quant": self.quant,
            "keep_special_tokens": self.keep_special_tokens,
            "answer_prefill": self.answer_prefill,
            "chat_template_kwargs": dict(sorted(self.chat_template_kwargs.items())),
        }


# The revisions are also listed in docs/reproducibility.md. Change both together.
MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec(
            "qwen2.5-7b",
            "Qwen/Qwen2.5-7B-Instruct",
            "a09a35458c702b33eeacc393d103063234e8bc28",
            32_768,
            role="main",
            tier="base",
            note="Main model.",
        ),
        ModelSpec(
            "llama3.1-8b",
            "meta-llama/Llama-3.1-8B-Instruct",
            "0e9e39f249a16976918f6564b8830bc894c89659",
            131_072,
            tier="base",
            note="Gated: the licence must be accepted on Hugging Face.",
        ),
        ModelSpec(
            "mistral-7b",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "c170c708c41dac9275d15a8fff4eca08d52bab71",
            32_768,
            tier="base",
            note="Its chat template has no system role, so prompts use one user turn.",
        ),
        ModelSpec(
            "gemma4-12b",
            "google/gemma-4-12B-it",
            "43c9d014b231474fa7212dbb48a762566c2b255d",
            262_144,
            note="Thinking stays off, the chat template's default.",
        ),
        ModelSpec(
            "medgemma2",
            "google/medgemma-2-E4B-it",
            "394ee9f08c07a240872abc64a7b63e0bb8cbc13b",
            131_072,
            note="Gated: Health AI Developer Foundations terms.",
        ),
        ModelSpec(
            "gpt-oss-20b",
            "openai/gpt-oss-20b",
            "6cee5e81ee83917806bbde320786a8fb61efebee",
            131_072,
            quant="native",
            chat_template_kwargs={"reasoning_effort": "low"},
            keep_special_tokens=True,
            answer_prefill=False,
            note="Reasoning model, set to low. Ships its own 4-bit MXFP4 weights.",
        ),
    ]
}

TIERS = ("base", "added")


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODELS)}") from None


def resolve_models(models) -> list[str]:
    """Turn "all", a tier name, one key, or a list of keys into a list of keys."""
    if models == "all":
        return [k for t in TIERS for k, m in MODELS.items() if m.tier == t]
    if models in TIERS:
        return [k for k, m in MODELS.items() if m.tier == models]
    if isinstance(models, str):
        models = [models]
    for k in models:
        get_model(k)
    return list(models)
