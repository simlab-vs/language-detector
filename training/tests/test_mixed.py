import random

import pytest

from mixed import COMBINATIONS, LAYOUTS, MIXED_TEXTS, Found, Mixed, characters, mixed, mixed_texts, score
from sets import Split


def pool():
    return {
        "de": [f"Das ist der deutsche Satz Nummer {index}." for index in range(10)],
        "fr": [f"Voici la phrase française numéro {index}." for index in range(10)],
        "it": [f"Questa è la frase italiana numero {index}." for index in range(10)],
        "en": [f"This is English sentence number {index}." for index in range(10)],
    }


def test_characters_leave_out_white_space_and_addresses():
    assert characters("Bonjour  à tous https://example.com anna@example.com www.example.org") == 12


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_mixed_text_has_a_block_per_language_and_their_characters(layout):
    text = mixed(("de", "fr", "it"), layout, pool(), random.Random(1))
    assert set(text.shares) == {"de", "fr", "it"}
    assert sum(text.shares.values()) == characters(text.text)
    blocks = text.text.split("\n\n") if layout == "lines" else [text.text]
    assert len(blocks) == (3 if layout == "lines" else 1)
    assert "\n" not in text.text.replace("\n\n", "")
    for tag in ("de", "fr", "it"):
        used = [sentence for sentence in pool()[tag] if sentence in text.text]
        assert 1 <= len(used) <= 3


def test_mixed_texts_are_reproducible_and_need_every_language_of_a_combination():
    test = pool()
    del test["it"]
    parts = Split(train={}, dev={}, test={"deu": test["de"], "fra": test["fr"], "eng": test["en"]})
    made = mixed_texts("source", parts)
    assert made == mixed_texts("source", parts)
    combinations = {text.combination for text in made}
    assert combinations == {("en", "de"), ("en", "fr"), ("de", "fr")}
    assert len(made) == len(combinations) * len(LAYOUTS) * MIXED_TEXTS
    assert all(combination in COMBINATIONS for combination in combinations)


def test_a_perfect_answer_finds_every_language_and_the_dominant_one():
    text = Mixed(("en", "de"), "lines", "", {"en": 30, "de": 70})
    perfect = score(text, Found("de", {"de": 0.7, "en": 0.3}))
    assert perfect.found and not perfect.false and perfect.dominant
    assert perfect.error == pytest.approx(0.0)


def test_missing_and_false_languages_and_the_share_error_are_scored():
    text = Mixed(("en", "de"), "paragraph", "", {"en": 30, "de": 70})
    wrong = score(text, Found("en", {"de": 0.8, "nl": 0.2}))
    assert not wrong.found and wrong.false and not wrong.dominant
    assert wrong.error == pytest.approx((0.1 + 0.3 + 0.2) / 2)
    assert not score(text, Found(None, {})).found


def test_bokmal_and_nynorsk_count_as_one_language():
    text = Mixed(("en", "nn"), "lines", "", {"en": 40, "nn": 60})
    found = score(text, Found("nb", {"nb": 0.5, "nn": 0.1, "en": 0.4}))
    assert found.found and not found.false and found.dominant
    assert found.error == pytest.approx(0.0)
