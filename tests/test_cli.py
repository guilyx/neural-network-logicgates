import json
from pathlib import Path

import pytest

from logicgates.cli import main


def test_train_prints_the_truth_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "xor", "--seed", "0"]) == 0
    out = capsys.readouterr().out
    assert "accuracy 100%" in out
    assert "1 1 ->" in out


def test_train_exits_1_when_the_model_cannot_learn(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "xor", "--mode", "perceptron", "--seed", "0", "--epochs", "500"]) == 1
    assert "WRONG" in capsys.readouterr().out


def test_bad_gate_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["train", "xnor"])


def test_plot_writes_a_png(tmp_path: Path) -> None:
    out = tmp_path / "b.png"
    assert main(["plot", "--out", str(out), "--epochs", "200"]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_fixtures_are_up_to_date(tmp_path: Path) -> None:
    """web/tests/fixtures/reference.json must match what the Python code produces today."""
    out = tmp_path / "reference.json"
    assert main(["fixtures", "--out", str(out)]) == 0
    committed = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "reference.json"
    assert json.loads(out.read_text()) == json.loads(committed.read_text()), "run: uv run logicgates fixtures"
