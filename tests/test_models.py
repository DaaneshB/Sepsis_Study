"""Label-token probability, truncation, and the health check.

The Hugging Face test builds a tiny random model on disk. It needs torch and transformers.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sepsis_eval.config import ModelSpec, get_model
from sepsis_eval.demo import FakeModel
from sepsis_eval.llm.health import health_check
from sepsis_eval.llm.huggingface import HFModel
from sepsis_eval.llm.tokens import label_token_probability, truncate_ids

VOCAB = {0: '{"', 1: "label", 2: '":', 3: " ", 4: "1", 5: "0", 6: ",", 7: " prob", 8: "}"}


def _decode(ids):
    return "".join(VOCAB[i] for i in ids)


def test_label_token_probability_reads_the_label_step():
    ids = [0, 1, 2, 3, 4, 6, 7, 8]  # {"label": 1, prob}
    logits = np.zeros((len(ids), len(VOCAB)))
    logits[4, 4], logits[4, 5] = 2.0, 0.0  # step 4 wrote the digit
    p = label_token_probability(_decode, ids, logits, [5], [4])
    assert p == pytest.approx(math.exp(2) / (math.exp(2) + 1))


def test_label_token_probability_with_the_answer_prefix():
    ids = [3, 4, 6, 7, 8]  # generated after the prefill {"label":
    logits = np.zeros((len(ids), len(VOCAB)))
    logits[1, 4], logits[1, 5] = 1.5, 0.0  # step 1 wrote the digit
    p = label_token_probability(lambda i: '{"label":' + _decode(i), ids, logits, [5], [4])
    assert p == pytest.approx(math.exp(1.5) / (math.exp(1.5) + 1))


def test_label_token_probability_uses_last_label():
    ids = [0, 1, 2, 3, 5, 8, 0, 1, 2, 3, 4, 8]  # a draft "0", then the final "1"
    logits = np.zeros((len(ids), len(VOCAB)))
    logits[4, 5] = 5.0
    logits[10, 4] = 1.0
    p = label_token_probability(_decode, ids, logits, [5], [4])
    assert p == pytest.approx(math.exp(1) / (math.exp(1) + 1))


def test_label_token_probability_none_without_label():
    assert label_token_probability(_decode, [7, 8], np.zeros((2, 9)), [5], [4]) is None


@pytest.mark.parametrize(
    "policy,expected", [("head", [0, 1, 2, 3]), ("tail", [6, 7, 8, 9]), ("head_tail", [0, 1, 8, 9])]
)
def test_truncate_ids(policy, expected):
    kept, cut = truncate_ids(list(range(10)), 4, policy)
    assert kept == expected and cut
    assert truncate_ids([1, 2], 4, policy) == ([1, 2], False)


def test_health_check_with_fake_model():
    hc = health_check(FakeModel(get_model("qwen2.5-7b"), malformed_rate=0))
    assert hc["passed"], hc
    bad = health_check(FakeModel(get_model("qwen2.5-7b"), malformed_rate=1.0))
    assert not bad["passed"]


def test_health_check_fails_on_a_wrong_answer():
    class SaysYes(FakeModel):
        def generate(self, prompt, *a, **k):
            g = super().generate(prompt, *a, **k)
            return replace(g, text=g.text.replace('"label": 0', '"label": 1'))

    hc = health_check(SaysYes(get_model("qwen2.5-7b"), malformed_rate=0))
    assert not hc["passed"] and "no infection" in hc["problems"][0]


def test_hf_model_end_to_end_on_tiny_local_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
    from tokenizers import models as tm
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    corpus = ['{"label": 1, "probability": 80}', "Read this discharge note Question 0 1"] * 40
    tok = Tokenizer(tm.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["<unk>", "<s>", "</s>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    ft = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    ft.chat_template = (
        "{% for m in messages %}<s>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}</s>{% endif %}"
    )
    ft.save_pretrained(tmp_path)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(ft),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=2048,
        )
    ).save_pretrained(tmp_path)
    m = HFModel(ModelSpec("tiny", str(tmp_path), None, 2048, quant="native"), device_map="cpu")
    assert m.zero_ids and m.one_ids
    assert m.loaded_dtype == "float32"  # recorded in the session for the merge check
    g = m.generate("Read this discharge note", 8, want_label_prob=True)
    assert g.n_output_tokens <= 8 and g.n_input_tokens > 0
    gp = m.generate("Read this discharge note", 6, want_label_prob=True, answer_prefix='{"label":')
    assert gp.text.startswith('{"label":') and gp.n_output_tokens <= 6
    text, cut = m.truncate("note " * 400, 150, "head_tail")
    assert cut and m.count_tokens(text) <= 152
    m.unload()


def test_non_finite_logits_give_no_probability():
    ids = [0, 1, 2, 3, 4, 8]
    logits = np.zeros((len(ids), len(VOCAB)))
    logits[4, 4] = np.inf
    assert label_token_probability(_decode, ids, logits, [5], [4]) is None


class _NoProbModel(FakeModel):
    def generate(self, prompt, max_new_tokens, want_label_prob=False, answer_prefix=""):
        g = super().generate(prompt, max_new_tokens, want_label_prob, answer_prefix)
        g.prob_token = None
        return g


def test_health_check_fails_without_label_probability():
    hc = health_check(_NoProbModel(get_model("qwen2.5-7b"), malformed_rate=0))
    assert not hc["passed"] and any("label-token" in p for p in hc["problems"])
