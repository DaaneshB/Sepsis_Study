"""Every parse tier, malformed JSON, missing probabilities, and empty output."""

from __future__ import annotations

import pytest

from sepsis_eval.llm.parsing import evidence_in_source, final_channel_text, parse_answer


def test_strict():
    r = parse_answer('{"label": 1, "probability": 85, "evidence": "fever and cultures"}')
    assert (r.tier, r.label, r.probability, r.evidence) == ("strict", 1, 0.85, "fever and cultures")
    assert r.prob_scale == "percent" and not r.inconsistent


def test_strict_needs_int_label_and_probability():
    assert parse_answer('{"label": "yes", "probability": 85}').tier == "lenient"
    assert parse_answer('{"label": 1}').tier == "lenient"


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"label": 0, "probability": 10, "evidence": "x"}\n```',
        'Sure! Here is my answer: {"label": 0, "probability": 10,}',
        "{'label': 0, 'probability': 10, 'evidence': 'x'}",
        '<think>maybe {"label": 1, "probability": 90}</think>{"label": 0, "probability": 10}',
    ],
)
def test_lenient(text):
    r = parse_answer(text)
    assert r.tier == "lenient" and r.label == 0 and r.probability == pytest.approx(0.10)


def test_reasoning_channel_uses_final_answer():
    text = (
        '<|channel|>analysis<|message|>first guess {"label": 1, "probability": 70}<|end|>'
        '<|start|>assistant<|channel|>final<|message|>{"label": 0, "probability": 20}<|return|>'
    )
    r = parse_answer(text)
    assert r.label == 0 and r.probability == pytest.approx(0.2)


def test_regex_tier():
    r = parse_answer("label: yes, probability: 70%")
    assert (r.tier, r.label, r.probability) == ("regex", 1, 0.7)


@pytest.mark.parametrize("text", ["", "   ", None, "I am not sure.", "{label: maybe}"])
def test_unparsed(text):
    r = parse_answer(text)
    assert r.tier == "unparsed" and r.label is None and not r.parsed


def test_fraction_probability_is_flagged():
    r = parse_answer('{"label": 1, "probability": 0.8}')
    assert r.probability == pytest.approx(0.8) and r.prob_scale == "fraction"


def test_inconsistent_flag():
    assert parse_answer('{"label": 1, "probability": 10}').inconsistent
    assert not parse_answer('{"label": 0, "probability": 10}').inconsistent


def test_probability_capped_at_100():
    assert parse_answer('{"label": 1, "probability": 250}').probability == 1.0


def test_whole_number_probability_is_percent():
    r = parse_answer('{"label": 0, "probability": 1}')
    assert r.probability == pytest.approx(0.01) and r.prob_scale == "percent"
    assert parse_answer("label: 0, probability: 1").probability == pytest.approx(0.01)


def test_final_channel_text_drops_reasoning_and_markers():
    text = (
        "<|channel|>analysis<|message|>secret reasoning<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Short summary.<|return|>"
    )
    assert final_channel_text(text) == "Short summary."
    assert final_channel_text("plain text") == "plain text"


def test_unfinished_reasoning_is_unparsed_not_a_draft_answer():
    text = '<|channel|>analysis<|message|>draft {"label": 1, "probability": 80} then'
    assert final_channel_text(text) is None
    r = parse_answer(text)
    assert r.tier == "unparsed" and r.label is None


def test_evidence_quote_is_checked_against_the_source():
    note = "Invented note. Blood cultures grew E. coli on day 2.\nShe was treated with ceftriaxone."
    assert evidence_in_source("blood cultures grew E. coli", note) is True
    assert evidence_in_source('"Blood  cultures grew E. coli ... treated with ceftriaxone"', note)
    assert evidence_in_source("cultures grew Klebsiella pneumoniae", note) is False
    assert evidence_in_source("", note) is None and evidence_in_source(None, note) is None


def test_evidence_matches_whole_words_and_every_piece():
    found = evidence_in_source
    src = "Temp 39 on arrival, lactate 4.5 and aseptic technique."
    assert found("temp 39 ... lactate 4.5", src) is True
    assert found("temp 39 ... lactate 4", src) is False
    assert found("septic", src) is False
    assert found("ab", src) is False
    assert found("...", src) is None
