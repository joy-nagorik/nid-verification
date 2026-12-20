"""Turning a cosine similarity into a verdict and a percentage (port of the FaceAiSharp service's MatchScore.cs).

The percentage is a display scale anchored to the decision thresholds, not a probability that two pictures
show the same person.
"""

import math

PERCENT_AT_NO_MATCH = 40.0
PERCENT_AT_MATCH = 75.0


def percentage(similarity: float, no_match: float, match: float) -> float:
    strong = match + (1 - match) * 0.4
    anchors = ((0.0, 0.0), (no_match, PERCENT_AT_NO_MATCH), (match, PERCENT_AT_MATCH), (strong, 95.0), (1.0, 100.0))
    if similarity <= 0:
        return 0.0
    for (x0, y0), (x1, y1) in zip(anchors, anchors[1:], strict=False):
        if similarity <= x1:
            # Round down so a score just below a threshold never displays as having reached it.
            return math.floor((y0 + (similarity - x0) / (x1 - x0) * (y1 - y0)) * 10) / 10
    return 100.0


def verdict(similarity: float, no_match: float, match: float) -> str:
    return "match" if similarity >= match else "no_match" if similarity <= no_match else "uncertain"
