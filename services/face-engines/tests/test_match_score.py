"""Port of MatchScoreTests.cs, plus the scale checks of the old service tests."""

import pytest

from app.match_score import percentage, verdict


@pytest.mark.parametrize(
    ("similarity", "percent", "expected"),
    [(-0.2, 0, "no_match"), (0.28, 40, "no_match"), (0.35, 57.5, "uncertain"), (0.42, 75, "match"), (1.0, 100, "match")],
)
def test_maps_similarity_to_percentage_and_verdict(similarity, percent, expected):
    assert percentage(similarity, 0.28, 0.42) == pytest.approx(percent, abs=0.11)
    assert verdict(similarity, 0.28, 0.42) == expected


def test_percentage_never_decreases_as_similarity_rises():
    values = [percentage(i / 100, 0.28, 0.42) for i in range(-100, 101)]

    assert values == sorted(values)


def test_insightface_thresholds_on_the_same_scale():
    assert percentage(0.25, 0.25, 0.40) == 40.0
    assert percentage(0.40, 0.25, 0.40) == 75.0
    assert percentage(0.3999, 0.25, 0.40) < 75.0
    assert percentage(-0.2, 0.25, 0.40) == 0.0
    assert verdict(0.30, 0.25, 0.40) == "uncertain"
