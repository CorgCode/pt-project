import sys
from pathlib import Path

import pandas as pd
import pytest

from evaluation import submit
from . import validate_publication


def test_all_validates_frozen_publication_instead_of_legacy_csvs(tmp_path, monkeypatch):
    (tmp_path / "benchmark.json").write_text('{"benchmark_id":"late-test"}')
    monkeypatch.setattr(submit, "BOARD", tmp_path)
    calls = []
    monkeypatch.setattr(validate_publication, "run", calls.append)
    monkeypatch.setattr(sys, "argv", ["submit", "--all"])
    submit.main()
    assert calls == [tmp_path]


def test_published_late_results_and_csv_are_consistent():
    validate_publication.run(Path(__file__).resolve().parents[2] / "scoreboard")


def test_changed_published_csv_is_rejected(tmp_path):
    source = Path(__file__).resolve().parents[2] / "scoreboard"
    board = tmp_path / "scoreboard"
    board.mkdir()
    for name in ("benchmark.json", "embedding_audit.json", "data", "results"):
        (board / name).symlink_to(source / name, target_is_directory=(source / name).is_dir())
    frame = pd.read_csv(source / "scoreboard.csv")
    frame.loc[0, "n_hosts"] += 1
    frame.to_csv(board / "scoreboard.csv", index=False)
    with pytest.raises(AssertionError):
        validate_publication.run(board)
