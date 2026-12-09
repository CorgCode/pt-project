"""Release bootstrap must reject substitute models and preserve existing credentials."""
import json

import pytest

from deploy.codebook import CHECKPOINT, SOURCE_ARCHIVE, provision, verify_models


def test_release_rejects_substitute_checkpoint_before_container_start(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"version": "multiday-codebook-v1", "files": {
        "model.pkl": "0" * 64, "model_code.tar": SOURCE_ARCHIVE}}))
    with pytest.raises(ValueError, match="original Codebook"):
        verify_models(tmp_path)


def test_release_rejects_modified_frozen_code_even_with_expected_checkpoint_hash(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"version": "multiday-codebook-v1", "files": {
        "model.pkl": CHECKPOINT, "model_code.tar": "0" * 64}}))
    with pytest.raises(ValueError, match="Frozen model source"):
        verify_models(tmp_path)


def test_existing_database_secrets_are_preserved_on_restart(tmp_path):
    directory = tmp_path / "secrets"
    provision(directory)
    original = {path.name: path.read_bytes() for path in directory.iterdir()}
    provision(directory)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == original
    assert (directory.stat().st_mode & 0o777) == 0o700
    assert "postgres:5432/pt" in (directory / "runtime-url").read_text()


def test_partial_secrets_fail_without_overwriting_credentials(tmp_path):
    directory = tmp_path / "secrets"
    directory.mkdir()
    (directory / "pg-admin").write_text("existing password")
    with pytest.raises(ValueError, match="Partial secret"):
        provision(directory)
    assert (directory / "pg-admin").read_text() == "existing password"
