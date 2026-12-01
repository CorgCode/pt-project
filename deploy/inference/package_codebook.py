"""Prepare a verified codebook release without training or changing its weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from deploy.inference.codebook_runtime import FROZEN_CODE_COMMIT, ROOT, parameters


def prepare_release(checkpoint, out):
    checkpoint, out = Path(checkpoint).resolve(), Path(out)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != parameters("multiday_codebook")["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the published multiday_codebook SHA-256")
    out.mkdir(parents=True, exist_ok=False)
    # Copy: a later edit to the original file must not alter the verified release.
    shutil.copyfile(checkpoint, out / "model.pkl")
    with (out / "model_code.tar").open("wb") as stream:
        subprocess.run(["git", "archive", FROZEN_CODE_COMMIT,
                        "experiments/multiday", "experiments/overnight"],
                       cwd=ROOT, stdout=stream, check=True)
    files = {}
    for name in ("model.pkl", "model_code.tar"):
        with (out / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({"version": "multiday-codebook-v1", "files": files}, indent=2) + "\n")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "PT_PROJECT_ML/fingerprint_codebook_recent/final/model.pkl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_release(args.checkpoint, args.out))
