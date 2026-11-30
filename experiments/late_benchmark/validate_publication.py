"""Check published late-window results without rescoring historical CSVs."""
import json
from pathlib import Path

import pandas as pd

from evaluation import scoreboard
from experiments.late_benchmark.publish import validate
from tools.check_repo import embedding_audit_errors, reference_errors


def run(board):
    board = Path(board)
    record = json.loads((board / "benchmark.json").read_text())
    processed = json.loads((board / "data/processed/manifest.json").read_text())
    results = scoreboard.load_results(board / "results")
    validate(results, processed, board / "data/reference", record["model_status"], record["protocol"])
    errors = embedding_audit_errors(board.parent) + reference_errors(board.parent)[0]
    if errors:
        raise ValueError("; ".join(errors))
    expected = scoreboard.full_table(results)
    actual = pd.read_csv(board / "scoreboard.csv")
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-12, atol=1e-12)
    print(f"Validated {len(results)} published configurations on days 88–90. "
          "Historical submission CSVs were not rescored; late vectors remain local.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2] / "scoreboard")
