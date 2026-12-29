import struct

import numpy as np
import scipy.sparse

import characters
from features import Space
from models import Training, file_of, fit, linear_file, quantised, scores


def test_quantised_weights_are_near_the_originals():
    weights = np.array([[0.5, -1.0], [0.25, 0.0]])
    scale, values = quantised(weights)
    assert values.dtype == np.int8
    assert np.abs(values * scale - weights).max() <= scale / 2 + 1e-9


def test_linear_files_have_the_crate_layout():
    space = Space(bits=2, longest_ngram=1, words=False)
    content = linear_file(space, ["da", "other"], np.ones((4, 2)), np.array([0.5, -0.5]))
    assert content[:8] == b"LDM1" + bytes([2, 1, 0, 2])
    assert content[8:24] == b"da".ljust(8, b"\0") + b"other".ljust(8, b"\0")
    _, first, second = struct.unpack("<3f", content[24:36])
    assert (first, second) == (0.5, -0.5)
    assert len(content) == 36 + 4 * 2


def test_a_linear_model_learns_separable_classes():
    rows = scipy.sparse.csr_matrix(np.array([[3, 0, 0, 0], [0, 0, 2, 1]] * 50, dtype=np.float32))
    labels = np.array([0, 1] * 50)
    training = Training("linear", 0, epochs=20, batch=10, learning_rate=0.1, weight_decay=0.0, seed=1)
    model = fit(training, Space(2, 1, False), rows, labels, 2)
    assert (scores(model, rows).argmax(1) == labels).all()


def test_naive_bayes_learns_separable_classes_and_writes_a_linear_file():
    rows = scipy.sparse.csr_matrix(np.array([[3, 0, 0, 0], [0, 0, 2, 1]] * 50, dtype=np.float32))
    labels = np.array([0, 1] * 50)
    training = Training("naive-bayes", 0, epochs=0, batch=0, learning_rate=0, weight_decay=0.1, seed=1)
    model = fit(training, Space(2, 1, False), rows, labels, 2)
    assert (scores(model, rows).argmax(1) == labels).all()
    content = file_of(model, Space(2, 1, False), ["da", "other"])
    assert content is not None and len(content) == 36 + 4 * 2


def test_the_onnx_file_of_the_character_network_gives_its_scores() -> None:
    import onnx
    import onnx.reference
    import torch

    model = characters.Network(classes=3, width=8).eval()
    rows = characters.encoded(["ceci est un texte", "this is a longer text of words"])
    content = characters.onnx_file(model, ["da", "nb", "other"])
    assert {prop.key: prop.value for prop in onnx.load_from_string(content).metadata_props} == {
        "classes": "da,nb,other"
    }
    evaluator = onnx.reference.ReferenceEvaluator(content)
    (scores,) = evaluator.run(["scores"], {"characters": rows.numpy()})
    with torch.no_grad():
        expected = model(rows).numpy()
    assert np.allclose(scores, expected, atol=1e-5)
