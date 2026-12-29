"""Exercise the matcher with synthetic line segments, without a data file."""

import pytest

from engine.data_models import KanjiComponent, NormalizedKanji, RecognitionResult
from engine.matcher import Matcher

HORIZONTAL = [(0, 0), (1, 0)]
VERTICAL = [(0, 0), (0, 1)]


def drawing(*strokes):
    # The matcher derives features from the points, not from the source SVG.
    return NormalizedKanji(
        character="",
        normalized_strokes=list(strokes),
        stroke_features=[],
        global_bounding_box=((0, 0), (1, 1)),
        global_centroid=(0.5, 0.5),
        source_component_tree=KanjiComponent(),
    )


@pytest.fixture
def matcher(monkeypatch):
    strokes = {
        "empty": drawing(),
        "vertical": drawing(VERTICAL),
        "horizontal": drawing(HORIZONTAL),
        "corner": drawing(HORIZONTAL, VERTICAL),
    }
    monkeypatch.setattr(Matcher, "_load_database", lambda self, path: strokes)
    return Matcher("unused")


def test_rank_and_limit_matches_by_shape(matcher):
    line = drawing(HORIZONTAL)
    best, other = matcher.recognize(line)

    assert best == RecognitionResult("horizontal", distance=0.0, confidence=1.0)
    assert other.character == "vertical"
    assert other.distance > best.distance
    assert 0 <= other.confidence < best.confidence
    assert matcher.recognize(line, top_n=1) == [best]


def test_assignment_ignores_stroke_order_direction_and_uniform_scaling(matcher):
    # Same corner, translated, enlarged and drawn backwards in reverse order.
    corner = drawing([(3, 9), (3, 5)], [(7, 5), (3, 5)])
    assert matcher.recognize(corner) == [
        RecognitionResult("corner", distance=0.0, confidence=1.0)
    ]


def test_prediction_also_considers_candidates_with_extra_strokes(matcher):
    line = drawing(VERTICAL)
    exact = matcher.recognize(line)
    predictions = matcher.recognize(line, predictive_mode=True)
    assert {r.character for r in exact} == {"vertical", "horizontal"}
    assert {r.character for r in predictions} == {"vertical", "horizontal", "corner"}

    corner = drawing(HORIZONTAL, VERTICAL)
    assert matcher.recognize(corner, predictive_mode=True) == matcher.recognize(corner)


def test_empty_drawing_and_too_many_strokes_return_no_candidates(matcher):
    assert matcher.recognize(drawing()) == []
    three_lines = drawing(HORIZONTAL, VERTICAL, HORIZONTAL)
    assert matcher.recognize(three_lines) == []
    assert matcher.recognize(three_lines, predictive_mode=True) == []


def test_repeated_points_produce_a_finite_distance(matcher):
    point = drawing([(4, 4), (4, 4)])
    results = matcher.recognize(point)
    assert len(results) == 2
    assert all(0 < result.distance < float("inf") for result in results)
    assert all(result.confidence == 1.0 for result in results)


def test_prediction_penalizes_an_extra_stroke_for_equal_shape_costs(matcher):
    # A point is equally far from both axes of the corner and either line.
    point = drawing([(0, 0)])
    results = matcher.recognize(point, predictive_mode=True)
    assert results[-1].character == "corner"
    assert results[-1].distance > results[0].distance
    assert results[-1].confidence < results[0].confidence


def test_missing_database_reports_the_path(tmp_path):
    with pytest.raises(RuntimeError, match="missing[.]db"):
        Matcher(str(tmp_path / "missing.db"))
