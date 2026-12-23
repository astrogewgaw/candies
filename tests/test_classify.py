from candies.base import Candy
from candies.classify import classify, onnxdir


def test_cpu(datadir):
    candy = Candy.load(datadir / "test.h5")
    candy = classify(candies=candy)[0]
    assert candy.probability > 0.5
    assert candy.label


def test_onnxdir(tmp_path, monkeypatch):
    """
    Models go to `~/onnxmodels`, unless only the old, misspelled folder exists.
    """
    monkeypatch.delenv("ONNX_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    old, new = tmp_path / "onxxmodels", tmp_path / "onnxmodels"
    assert onnxdir() == new
    old.mkdir()
    assert onnxdir() == old
    new.mkdir()
    assert onnxdir() == new
    monkeypatch.setenv("ONNX_HOME", str(tmp_path / "a" / "b"))
    assert onnxdir() == tmp_path / "a" / "b"
