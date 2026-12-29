"""Run a panel model with Hugging Face `transformers`, inside the Colab session.

Models load at a pinned revision in 4-bit, and decode greedily (no sampling).
"""

from __future__ import annotations

import gc
import time

from ..config import ModelSpec
from .base import TRUNCATION_MARKER, BaseModel, Generation
from .parsing import final_channel_text
from .tokens import digit_token_ids, label_token_probability, truncate_ids


class HFModel(BaseModel):
    """A panel model on the GPU."""

    def __init__(self, spec: ModelSpec, device_map: str = "auto"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not spec.hf_id:
            raise ValueError(f"{spec.key} has no Hugging Face repo id in config.MODELS")
        self.spec = spec
        self._torch = torch
        kw = {"revision": spec.revision} if spec.revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, **kw)
        model_kw = dict(kw, device_map=device_map)
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        if spec.quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            if spec.quant == "4bit":
                model_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16 if _bf16_ok(torch) else torch.float16,
                )
                model_kw[dtype_kw] = torch.bfloat16 if _bf16_ok(torch) else torch.float16
            else:
                model_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif spec.quant == "bf16":
            model_kw[dtype_kw] = torch.bfloat16 if _bf16_ok(torch) else torch.float16
        else:  # native: the format the checkpoint ships in
            model_kw[dtype_kw] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **model_kw)
        self.model.eval()
        self.compute_dtype = compute_dtype_for(spec)
        # "auto" depends on the checkpoint and the GPU, so record what was loaded.
        self.loaded_dtype = "+".join(
            sorted({str(p.dtype).replace("torch.", "") for p in self.model.parameters()})
        )
        self.zero_ids, self.one_ids = digit_token_ids(self.tokenizer)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int, policy: str) -> tuple[str, bool]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text, False
        if policy == "head_tail":
            budget = max(max_tokens - self.count_tokens(TRUNCATION_MARKER), 2)
            half = budget // 2
            return (
                self.tokenizer.decode(ids[:half])
                + TRUNCATION_MARKER
                + self.tokenizer.decode(ids[-(budget - half) :])
            ), True
        kept, _ = truncate_ids(ids, max_tokens, policy)
        return self.tokenizer.decode(kept), True

    def _encode_chat(self, prompt: str, answer_prefix: str = ""):
        msgs = [{"role": "user", "content": prompt}]
        if not answer_prefix:
            enc = self.tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                **self.spec.chat_template_kwargs,
            )
        else:  # write the start of the answer into the model's own turn
            text = (
                self.tokenizer.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.spec.chat_template_kwargs,
                )
                + answer_prefix
            )
            enc = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        # Some tokenizers add token_type_ids, which causal models do not accept.
        return {k: v.to(self.model.device) for k, v in enc.items() if k != "token_type_ids"}

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        want_label_prob: bool = False,
        answer_prefix: str = "",
    ) -> Generation:
        torch = self._torch
        enc = self._encode_chat(prompt, answer_prefix)
        n_in = int(enc["input_ids"].shape[-1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,  # override the model's defaults
                return_dict_in_generate=True,
                output_logits=want_label_prob,
            )
        seconds = time.perf_counter() - t0
        gen_ids = out.sequences[0, n_in:].tolist()
        text = answer_prefix + self.tokenizer.decode(
            gen_ids, skip_special_tokens=not self.spec.keep_special_tokens
        )
        clean = final_channel_text(text)
        if clean is None:
            clean = ""
        elif self.spec.keep_special_tokens:
            clean = self.tokenizer.decode(
                self.tokenizer.encode(clean, add_special_tokens=False), skip_special_tokens=True
            ).strip()
        prob = None
        if want_label_prob and getattr(out, "logits", None):
            steps = [lg[0].float().cpu() for lg in out.logits]
            prob = label_token_probability(
                lambda ids: answer_prefix + self.tokenizer.decode(ids, skip_special_tokens=True),
                gen_ids,
                steps,
                self.zero_ids,
                self.one_ids,
            )
        if prob is not None and final_channel_text(text) is None:
            prob = None  # the label came from unfinished reasoning
        return Generation(text, n_in, len(gen_ids), seconds, prob, clean)

    def generation_config_dict(self) -> dict:
        try:
            return self.model.generation_config.to_dict()
        except Exception:  # noqa: BLE001
            return {}

    def unload(self) -> None:
        del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _bf16_ok(torch) -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def compute_dtype_for(spec: ModelSpec) -> str:
    """The number format this machine computes in.

    bf16 and fp16 can give different answers, so this is part of the run id. A run started on an
    A100 and continued on a T4 becomes a new run.
    """
    try:
        import torch
    except ImportError:
        return f"{spec.quant}-no-torch"
    if not torch.cuda.is_available():
        return f"{spec.quant}-cpu"
    return f"{spec.quant}-{'bf16' if _bf16_ok(torch) else 'fp16'}"


def load_tokenizers(specs) -> dict:
    """{model key: tokenizer}, without the weights. One that fails to load is replaced by its error."""
    from transformers import AutoTokenizer

    out = {}
    for spec in specs:
        try:
            out[spec.key] = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
        except Exception as e:  # noqa: BLE001 - one missing licence must not stop the others
            out[spec.key] = e
    return out


def load_model(spec: ModelSpec) -> BaseModel:
    return HFModel(spec)
