import pytest

import features
from pipeline import without_english_lookalikes


@pytest.mark.skipif(not features.TOOLS.exists(), reason="needs the release build of the tools")
def test_texts_of_other_labels_that_read_as_english_are_dropped(tmp_path):
    rows = [
        ("dan", "Thank you for your order, we will send it to you tomorrow morning"),
        ("dan", "Tak for din bestilling, vi sender den til dig i morgen tidlig"),
        ("eng", "Thank you for your order, we will send it tomorrow"),
    ]
    assert without_english_lookalikes(rows, tmp_path / "langid.tsv") == rows[1:]
