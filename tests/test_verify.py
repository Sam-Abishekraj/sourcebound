from sourcebound.answer import SYSTEM_PROMPT, attach_citation
from sourcebound.refusal import REFUSAL_TEXT
from sourcebound.types import Citation
from sourcebound.verify import support_score, verify

PASSAGE = "Full-time employees accrue 18 working days of annual leave per year."


def _citation(text: str = PASSAGE) -> Citation:
    return Citation(1, "leave/0000", "leave-policy", "Leave", "Annual leave", "leave.md", text)


def test_verbatim_sentence_is_supported():
    answer = attach_citation(PASSAGE, 1)
    result = verify(answer, [_citation()], min_overlap=0.6)
    assert result.status == "verified"
    assert result.claims[0].supported
    assert result.claims[0].score == 1.0
    assert "[1]" in result.answer


def test_changed_number_is_rejected():
    claim = "Full-time employees accrue 19 working days of annual leave per year [1]."
    result = verify(claim, [_citation()], min_overlap=0.6)
    assert result.status == "unsupported"
    assert result.claims[0].score == 0.0
    assert result.answer == ""


def test_citation_marker_is_not_required_in_the_passage():
    score = support_score(
        "Full-time employees accrue 18 working days of annual leave per year.",
        PASSAGE,
    )
    assert score == 1.0


def test_uncited_sentence_is_dropped_and_status_is_partial():
    answer = f"{attach_citation(PASSAGE, 1)} The office also allows dogs."
    result = verify(answer, [_citation()], min_overlap=0.6)
    assert result.status == "partial"
    assert "dogs" not in result.answer
    assert result.claims[1].supported is False


def test_unknown_citation_number_is_unsupported():
    result = verify("Employees accrue 18 working days [3].", [_citation()], min_overlap=0.6)
    assert result.claims[0].supported is False


def test_words_that_are_not_in_the_passage_fail_the_overlap_bar():
    result = verify(
        "The stipend also covers a standing desk and a second monitor [1].",
        [_citation()],
        min_overlap=0.6,
    )
    assert result.claims[0].supported is False


def test_prompt_tells_the_model_the_refusal_string():
    assert REFUSAL_TEXT in SYSTEM_PROMPT
