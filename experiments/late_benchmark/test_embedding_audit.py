import hashlib

import pandas as pd
import pytest

from .audit_embeddings import audit_matrix, sql_roundtrip


def test_matrix_and_sql_coordinate_roundtrip(tmp_path):
    path = tmp_path / "vectors.csv"
    path.write_text("host_id,emb_0,emb_1\na,0.123456789012345,2\nb,3,-4\nc,2,7\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frame, report = audit_matrix(path, ["a", "b", "c"], 2, digest)
    assert report["hosts"] == 3
    assert sql_roundtrip(frame)["coordinates_exact"]
    with pytest.raises(ValueError, match="checksum"):
        audit_matrix(path, ["a", "b", "c"], 2, "0" * 64)
    with pytest.raises(ValueError, match="host IDs"):
        audit_matrix(path, ["b", "a", "c"], 2, digest)
    with pytest.raises(ValueError, match="coordinate order"):
        audit_matrix(path, ["a", "b", "c"], 3, digest)


@pytest.mark.parametrize("contents", [
    "host_id,emb_1,emb_0\na,1,2\nb,2,3\n",
    "host_id,emb_0,emb_1\na,0,0\nb,2,3\n",
    "host_id,emb_0,emb_1\na,nan,1\nb,2,3\n",
    "host_id,emb_0,emb_1\na,1,2\na,2,3\n",
])
def test_matrix_audit_rejects_corrupt_storage(tmp_path, contents):
    path = tmp_path / "bad.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        audit_matrix(path, ["a", "b"], 2, hashlib.sha256(path.read_bytes()).hexdigest())
