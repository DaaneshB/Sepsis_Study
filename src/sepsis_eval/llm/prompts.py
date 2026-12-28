"""Prompts (Step 6): one yes/no question per outcome, answered as JSON.

Arm A asks the question about the note. Arm B first asks the same model for a summary, then
asks the same question about the summary.

Change the wording on the dev split only, then raise PROMPT_VERSION. The version and the text
are part of the run id, so an edited prompt always starts a new run. Every prompt is one user
turn, because the Mistral chat template has no system role.
"""

from __future__ import annotations

import hashlib

PROMPT_VERSION = "p2-draft"

# Each question states the rule that its reference label uses (sql/02 to sql/04), so a model
# is scored against the definition it was given. The sepsis and septic shock labels are
# diagnosis codes, so those questions ask what the care team diagnosed.
#
# The contaminant rule is the same as in sql/02_label_bsi.sql. Change both together.
BSI_CONTAMINANT_RULE = (
    "Common skin bacteria (coagulase-negative staphylococci such as Staphylococcus "
    "epidermidis, Corynebacterium or diphtheroids other than Corynebacterium diphtheriae, "
    "Cutibacterium or Propionibacterium, Bacillus other than anthracis, Micrococcus, "
    "viridans streptococci, Aerococcus or Rhodococcus) count only if the same organism grew "
    "in two or more separate blood cultures drawn on the same or the next day and the "
    "patient was started on an antibiotic from the day before to two days after the first "
    "of those cultures; any other organism counts from a single culture."
)

QUESTIONS: dict[str, str] = {
    "bsi": (
        "Did this patient have a bloodstream infection during this hospital stay? "
        "Count it as yes if a blood culture drawn during this stay grew an organism."
        + (" " + BSI_CONTAMINANT_RULE if BSI_CONTAMINANT_RULE else "")
    ),
    "sepsis": (
        "Did the care team diagnose this patient with sepsis during this hospital "
        "stay? Sepsis, severe sepsis and septic shock all count as yes."
    ),
    "septic_shock": (
        "Did the care team diagnose this patient with septic shock during this "
        "hospital stay? Septic shock is sepsis with low blood pressure that "
        "needs vasopressor medicines."
    ),
    "death": (
        "Did this patient die during this hospital stay? Count only a death before "
        "discharge, not a later one."
    ),
}

# The start of every answer, written into the model's turn (not for reasoning models). The
# label digit then comes at one fixed place, where its probability is read.
ANSWER_PREFIX = '{"label":'

_DOC_NAME = {"note": "discharge note", "summary": "summary of a discharge note"}

QUESTION_TEMPLATE = """Read this {doc}, then answer one yes/no question about it.

<<<
{text}
>>>

Question: {question}

Reply with only a JSON object and no other text, in exactly this form:
{{"label": 1 or 0, "probability": 0 to 100, "evidence": "a short quote from the {doc_short}"}}
label is 1 for yes and 0 for no. probability is how likely the answer is yes, from 0 to 100.
Keep the evidence quote under 25 words."""

SUMMARY_TEMPLATE = """Write a short clinical summary of this hospital discharge note, about 150 words.
Cover the main problems, key findings and test results, treatments, and how the stay
ended. Use only information in the note.

<<<
{text}
>>>

Summary:"""

HEALTH_CHECK_NOTE = (
    "Invented example, not a patient. A 40-year-old came in after falling on an outstretched "
    "hand. X-ray showed a distal radius fracture, treated with a cast. Vital signs and blood "
    "tests were normal. No infection. Discharged home the next day with follow-up in clinic."
)


def question_prompt(outcome: str, text: str, source: str = "note") -> str:
    if outcome not in QUESTIONS:
        raise KeyError(f"no question for outcome {outcome!r}")
    doc = _DOC_NAME[source]
    return QUESTION_TEMPLATE.format(
        doc=doc, doc_short=source, text=text, question=QUESTIONS[outcome]
    )


def summary_prompt(text: str) -> str:
    return SUMMARY_TEMPLATE.format(text=text)


def prompt_hash() -> str:
    """Hash of all prompt text, so an edit without a new version is still caught."""
    blob = "\n".join(
        [
            PROMPT_VERSION,
            QUESTION_TEMPLATE,
            SUMMARY_TEMPLATE,
            ANSWER_PREFIX,
            *[f"{k}={v}" for k, v in sorted(QUESTIONS.items())],
            *[f"doc:{k}={v}" for k, v in sorted(_DOC_NAME.items())],
        ]
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
