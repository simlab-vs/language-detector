import math

import pytest

import report
from report import BUCKETS, accuracies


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


def test_outcomes_are_right_wrong_or_unsure_and_sum_to_all():
    rows = [("deu", "Danke"), ("nno", "takk!"), ("fra", "Merci"), ("ita", "Prego"), ("ron", "Salut")]
    predicted = ["de", "nb", "none", "es", "other"]
    index = BUCKETS.index((3, 6))
    found = {outcome: accuracies(rows, predicted, outcome) for outcome in ("right", "wrong", "unsure")}
    assert {outcome: scores["targets"][index] for outcome, scores in found.items()} == {
        "right": 50.0,
        "wrong": 25.0,
        "unsure": 25.0,
    }
    assert found["right"]["other"][index] == found["right"]["nb"][index] == 100.0
    assert math.isnan(found["right"]["targets"][0 if index else 1])


def test_short_texts_of_a_language_are_the_mean_over_the_sources_that_have_them(tmp_path):
    (tmp_path / "sets" / "test").mkdir(parents=True)
    tables = {"ud": ["dan\tHej", "dan\tTak", "nno\tTakk", "dan\tTak for i dag alle"], "ntrex": ["dan\tTak!"]}
    given = {"ud": ["da", "none", "nb", "sv"], "ntrex": ["da"]}
    for name in report.UNSEEN:
        rows = "".join(f"{row}\n" for row in tables.get(name, []))
        (tmp_path / "sets" / "test" / f"{name}-cut.tsv").write_text(rows, encoding="utf-8")
        answers = "\n".join(["own", *given.get(name, [])]) + "\n"
        (tmp_path / "predictions" / f"{name}-cut.tsv").write_text(answers, encoding="utf-8")
    assert report.unseen_short("own", "da") == 75.0
    assert report.unseen_short("own", "nn") == 100.0
    assert math.isnan(report.unseen_short("own", "pl"))
