from sourcebound.refusal import REFUSAL_TEXT, should_refuse


def test_refusal_text_is_exact():
    assert REFUSAL_TEXT == "not found in the docs"


def test_missing_score_refuses():
    assert should_refuse(None, 0.0)


def test_score_below_threshold_refuses():
    assert should_refuse(-0.01, 0.0)


def test_score_equal_to_threshold_answers():
    assert not should_refuse(0.0, 0.0)


def test_score_above_threshold_answers():
    assert not should_refuse(2.5, 0.0)
