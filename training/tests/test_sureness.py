import numpy as np
import pytest

from recipe import CLASSES
from sureness import Scored, best_shortness


def texts(shortness):
    """Texts of ten characters whose language is drawn from the crate's probabilities with ``shortness``."""
    generator = np.random.default_rng(1)
    scores = generator.normal(scale=3.0, size=(20_000, len(CLASSES))).astype(np.float32)
    scores[:, CLASSES.index("nn")] = -50.0
    size = np.full(len(scores), 10)
    drawn = Scored(scores, np.zeros(len(scores), dtype=int), size, size).probabilities(shortness)
    truth = (drawn.cumsum(axis=1) > generator.random(len(scores))[:, None]).argmax(axis=1)
    return Scored(scores, truth, size, size)


def test_probabilities_sum_to_one_and_are_less_sure_with_more_shortness():
    found = texts(2.0)
    assert np.allclose(found.probabilities(2.0).sum(axis=1), 1.0)
    assert (found.probabilities(4.0).max(axis=1) <= found.probabilities(1.0).max(axis=1)).all()


def test_the_best_shortness_is_the_one_the_languages_were_drawn_with():
    assert best_shortness(texts(3.0)) == pytest.approx(3.0, abs=0.7)
