import pytest

import report


@pytest.fixture(autouse=True)
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT", tmp_path)
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "ud.tsv").write_text("own\tlangid\nde\ten\nfr\tfr\n", encoding="utf-8")


def test_predictions_are_the_column_of_the_detector():
    assert report.predictions("langid", "ud") == ["en", "fr"]


@pytest.mark.parametrize(("detector", "name"), [("own", "ntrex"), ("run:linear", "ud")])
def test_a_table_without_predictions_is_an_error(detector, name):
    with pytest.raises(FileNotFoundError, match=name):
        report.predictions(detector, name)


def test_a_detector_without_predictions_is_an_error():
    with pytest.raises(LookupError, match="lingua-22"):
        report.predictions("lingua-22", "ud")
