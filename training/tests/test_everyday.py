from corpora import TAGS
from everyday import outcome, words


def test_every_language_has_everyday_words():
    assert {tag for tag, _ in words()} == set(TAGS.values())
    assert all(word and word == word.strip() for _, word in words())


def test_a_word_of_several_languages_is_right_in_each():
    languages = {"hej": {"da", "sv"}, "takk": {"nb"}}
    assert outcome("Hej", "sv", languages) == outcome("Hej", "da", languages) == "right"
    assert outcome("Hej", "nn", languages) == "wrong"
    assert outcome("Takk", "nn", languages) == "right"
    assert outcome("Hej", "none", languages) == "unsure"
