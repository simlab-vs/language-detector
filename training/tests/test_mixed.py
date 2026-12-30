import random

import pytest

from mixed import (
    COMBINATIONS,
    LAYOUTS,
    MIXED_TEXTS,
    SINGLE_BLOCKS,
    Found,
    Mixed,
    characters,
    found_in,
    mixed,
    mixed_texts,
    score,
)


def parts():
    return {
        "deu": [f"Das ist der deutsche Satz Nummer {index}." for index in range(20)],
        "fra": [f"Voici la phrase française numéro {index}." for index in range(20)],
        "eng": [f"This is English sentence number {index}." for index in range(20)],
        "ces": [f"Toto je česká věta číslo {index}." for index in range(20)],
    }


def text_of(layout, combination=("de", "fr")):
    pool = {"de": {"deu": parts()["deu"]}, "fr": {"fra": parts()["fra"]}}
    return mixed(combination, layout, pool, random.Random(1))


def sentences(text):
    return [sentence for language in parts().values() for sentence in language if sentence in " ".join(text.split())]


def test_characters_are_of_the_words_the_detector_reads():
    assert characters("Bonjour  à tous https://example.com anna@example.com www.example.org CH93 0123") == 16


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_text_has_segments_of_each_language_and_their_characters(layout):
    text = text_of(layout)
    assert set(text.shares) == {"de", "fr"}
    if layout not in ("wrapped", "quoted"):
        assert sum(text.shares.values()) == sum(characters(sentence) for sentence in sentences(text.text))


def test_a_text_in_one_language_has_several_blocks_of_it():
    text = text_of("paragraphs", ("de",))
    assert set(text.shares) == {"de"}
    assert len(text.text.split("\n\n")) == SINGLE_BLOCKS


def test_wrapped_and_quoted_lines_are_short_and_only_the_first_quoted_block_has_no_mark():
    assert max(len(line) for line in text_of("wrapped").text.split("\n")) <= 78
    first, second = text_of("quoted").text.split("\n\n")
    assert not any(line.startswith(">") for line in first.split("\n"))
    assert all(line.startswith("> ") for line in second.split("\n"))


def test_a_bilingual_line_has_both_languages():
    for line in text_of("bilingual lines").text.split("\n"):
        assert "deutsche" in line and "française" in line and " / " in line


def test_a_short_line_of_one_language_is_between_lines_of_the_other():
    lines = text_of("short line between").text.split("\n")
    german = ["deutsche" in line for line in lines]
    assert german[0] == german[-1] != german[len(lines) // 2]
    assert german.count(german[len(lines) // 2]) == 1


def test_texts_are_reproducible_and_need_every_language_of_a_combination():
    made = mixed_texts("table", [parts()])
    assert made == mixed_texts("table", [parts()])
    combinations = {text.combination for text in made}
    assert combinations == {("de",), ("fr",), ("en",), ("other",), ("en", "de"), ("en", "fr"), ("de", "fr")}
    assert combinations <= set(COMBINATIONS)
    assert len(made) == len(combinations) * len(LAYOUTS) * MIXED_TEXTS


def test_the_characters_of_probable_parts_are_summed_by_language():
    parts = [[0, 9, "de", 0.99, 8], [10, 20, "en", 0.6, 9], [21, 30, None, None, 7], [31, 40, "de", 0.7, 6]]
    row = {"detect": "de", "parts": parts}
    assert found_in(row, 0.0) == Found("de", {"de": 14, "en": 9})
    assert found_in(row, 0.7) == Found("de", {"de": 14})
    assert found_in(row, 0.95) == Found("de", {"de": 8})


def test_a_perfect_answer_finds_every_language_and_the_main_one():
    perfect = score(Mixed(("en", "de"), "wrapped", "", {"en": 30, "de": 70}), Found("de", {"de": 7, "en": 3}))
    assert perfect.found and not perfect.false and perfect.detected and perfect.largest
    assert perfect.error == pytest.approx(0.0)


def test_missing_and_false_languages_and_the_share_error_are_scored():
    text = Mixed(("en", "de"), "wrapped", "", {"en": 30, "de": 70})
    wrong = score(text, Found("en", {"de": 8, "nl": 2}))
    assert not wrong.found and wrong.false and not wrong.detected and wrong.largest
    assert wrong.error == pytest.approx((0.1 + 0.3 + 0.2) / 2)
    nothing = score(text, Found(None, {}))
    assert not nothing.found and not nothing.false and not nothing.largest


def test_bokmal_and_nynorsk_count_as_one_language():
    text = Mixed(("en", "nn"), "wrapped", "", {"en": 40, "nn": 60})
    found = score(text, Found("nb", {"nb": 5, "nn": 1, "en": 4}))
    assert found.found and not found.false and found.detected
    assert found.error == pytest.approx(0.0)
