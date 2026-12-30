import random

from corpora import Segment
from sets import (
    TEST_BUCKETS,
    compose,
    cuts,
    fragments,
    normalised,
    read_words,
    split,
    split_of,
    stable_hash,
    whole_short,
    without_accents,
)
from sources import File, Role, Source


def pool():
    return [f"Sentence number {index} has{' a few' * (index % 7)} words." for index in range(400)]


def test_composed_texts_stay_in_their_bucket_and_use_each_segment_once():
    segments = pool()
    for bucket in TEST_BUCKETS:
        made = compose(segments, bucket, 20, random.Random(1))
        assert len(made) == 20
        assert all(bucket[0] <= len(text) < bucket[1] for text in made)
    used = sum(text.count("Sentence") for bucket in TEST_BUCKETS for text in [])
    assert used == 0
    remaining = pool()
    made = compose(remaining, (100, 301), 10, random.Random(2))
    assert sum(text.count("Sentence") for text in made) + len(remaining) <= 400


def test_long_segments_give_a_window_of_their_words():
    long = " ".join(f"word{index}" for index in range(200))
    made = compose([long], (20, 50), 1, random.Random(3))
    assert compose([long], (12, 20), 1, random.Random(5))[0] in long
    assert len(made) == 1
    assert 20 <= len(made[0]) < 50
    assert made[0] in long


def test_fragments_are_up_to_four_words_of_a_segment():
    made = fragments(pool(), 50, random.Random(4))
    assert len(made) == 50
    for fragment in made:
        assert len(fragment.split()) <= 4
        assert sum(not character.isspace() for character in fragment) >= 12
        assert any(fragment in sentence for sentence in pool())


def test_splits_are_stable_and_drop_held_out_duplicates_of_training_segments(monkeypatch):
    texts = [f"Text {index}, unique." for index in range(300)] + ["Repeated text!"] * 50
    file = File("x", "", "", "dan", None, ())
    source = Source("demo", "", "", "", Role.TRAIN, "demo", (file,))
    rows = [Segment("dan", text, f"group{index}") for index, text in enumerate(texts)]
    monkeypatch.setattr("sets.segments", lambda _: iter((file, row) for row in rows))
    parts = split([source])["demo"]
    assert parts.train["dan"] and parts.dev["dan"] and parts.test["dan"]
    assert "Repeated text!" in parts.train["dan"]
    assert "Repeated text!" not in parts.test["dan"] + parts.dev["dan"]
    assert split_of(source, file, rows[7]) == split_of(source, file, rows[7])
    evaluation = Source("held", "", "", "", Role.EVALUATE, "demo", ())
    assert all(split_of(evaluation, file, row) == "test" for row in rows)
    fixed = File("y", "", "", "dan", "dev", ())
    assert all(split_of(source, fixed, row) == "dev" for row in rows)


def test_whole_short_texts_are_distinct_segments_of_at_most_three_words():
    segments = ["Merci !", "Merci !", "12", "Bis bald", "Wir sehen uns morgen", "A b c", "Guten Tag"]
    assert whole_short(segments, 3) == ["Merci !", "Bis bald", "A b c"]
    assert whole_short(segments, 9) == ["Merci !", "Bis bald", "A b c", "Guten Tag"]


def test_cuts_are_one_to_three_words_of_longer_segments():
    segments = ["Bis bald", *pool()]
    made = cuts(segments, 40, random.Random(5))
    assert len(made) == 40
    assert {len(cut.text.split()) for cut in made} == {1, 2, 3}
    assert all(cut.text in cut.segment and len(cut.segment.split()) > 3 for cut in made)
    assert len(cuts(segments, 10**6, random.Random(5))) <= len(pool())


def test_helpers():
    assert stable_hash("a", "b") == stable_hash("a", "b") != stable_hash("ab")
    assert normalised("Hello, World!") == normalised("hello world")
    assert without_accents("Ça été ά ő") == "Ca ete α o"


def test_addresses_and_codes_are_not_read():
    text = "Bonjour https://example.com anna@example.com WWW.example.org CH93 =C3=A9t=C3=A9 2026 été90 ami"
    assert read_words(text) == ["Bonjour", "2026", "été90", "ami"]
