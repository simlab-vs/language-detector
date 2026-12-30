import pytest

import features
from features import Space
from models import Training
from pipeline import accentless_copies, english_lookalikes
from recipe import Augment, Recipe


@pytest.mark.skipif(not features.TOOLS.exists(), reason="needs the release build of the tools")
def test_texts_of_other_labels_that_read_as_english_are_lookalikes(tmp_path):
    rows = [
        ("dan", "Thank you for your order, we will send it to you tomorrow morning"),
        ("dan", "Tak for din bestilling, vi sender den til dig i morgen tidlig"),
        ("eng", "Thank you for your order, we will send it tomorrow"),
    ]
    assert english_lookalikes(rows, tmp_path / "langid.tsv") == [True, False, False]


def recipe(share):
    return Recipe(
        name="demo",
        description="",
        seed=1,
        space=Space(18, 5, True),
        training=Training("linear", 0, 1, 1, 0.1, 0.0, 1),
        data=(),
        augment=Augment(upper=0.0, without_accents=0.0, short_without_accents=share),
        drop_english=False,
    )


def test_accentless_copies_are_of_the_texts_with_accents_only():
    rows = [("fra", "à bientôt"), ("fra", "merci")] * 50
    assert accentless_copies(recipe(1.0), rows) == [("fra", "a bientot")] * 50
    assert accentless_copies(recipe(0.0), rows) == []
    assert 0 < len(accentless_copies(recipe(0.5), rows)) < 50
