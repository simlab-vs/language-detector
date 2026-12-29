import gzip
import io
import json
import tarfile

from corpora import conllu, jsonl, label, one_line, tatoeba
from sources import File


def test_tatoeba_archives_give_a_segment_per_sentence(tmp_path):
    path = tmp_path / "t.tar"
    with tarfile.open(path, "w") as archive:
        data = b"1\tdan\tHej  med\tdig\n2\tdan\t \n"
        info = tarfile.TarInfo("dan.tsv")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    segments = list(tatoeba(path, File("t.tar", "", "", None, None, ())))
    assert [(s.language, s.text, s.group) for s in segments] == [("dan", "Hej med dig", "tatoeba:1")]


def test_conllu_gives_the_text_lines(tmp_path):
    path = tmp_path / "x.conllu"
    path.write_text("# sent_id = 1\n# text = Hallo  Welt\n1\tHallo\n\n# text = Zweite\n")
    segments = list(conllu(path, File("x.conllu", "", "", "deu", None, ())))
    assert [s.text for s in segments] == ["Hallo Welt", "Zweite"]
    assert {s.language for s in segments} == {"deu"}


def test_labels():
    assert label("nob") == "nb"
    assert label("nno") == "nn"
    assert label("cat") == "other"
    assert one_line(" a\tb\r\nc ") == "a b c"


def test_json_lines_give_a_segment_per_paragraph_of_the_first_rows(tmp_path):
    path = tmp_path / "c.json.gz"
    rows = [{"text": "First  part\n\nSecond part"}, {"text": "Later"}]
    path.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))
    options = (("text", "text"), ("paragraphs", "yes"), ("rows", "1"))
    segments = list(jsonl(path, File("c.json.gz", "", "", "eng", None, options)))
    assert [(s.language, s.text, s.group) for s in segments] == [
        ("eng", "First part", "c.json.gz:0"),
        ("eng", "Second part", "c.json.gz:0"),
    ]


def test_json_lines_give_a_segment_per_line_by_default(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps({"text": "One\ntwo"}) + "\n")
    segments = list(jsonl(path, File("c.jsonl", "", "", "eng", None, ())))
    assert [s.text for s in segments] == ["One two"]
