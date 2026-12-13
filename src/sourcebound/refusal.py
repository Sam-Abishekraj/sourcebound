"""When to stop instead of answering.

The cross-encoder returns a raw logit. Higher means the passage is a better
match for the question. The threshold is a logit, not a probability, and it
lives in settings so the eval and the API use the same cutoff.
"""

REFUSAL_TEXT = "not found in the docs"


def should_refuse(score: float | None, threshold: float) -> bool:
    """Refuse when there is no score, or the score is under the threshold.

    A score equal to the threshold is enough to try an answer. Verification
    can still refuse afterwards if the draft is not supported.
    """
    if score is None:
        return True
    return score < threshold
