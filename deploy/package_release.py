"""Create a portable release with the verified model and optional prebuilt images."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from deploy.codebook import ROOT, verify_models


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-image")
    parser.add_argument("--inference-image")
    args = parser.parse_args()
    if bool(args.site_image) != bool(args.inference_image):
        parser.error("Supply both release images or neither")
    model_digest = verify_models(args.models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise ValueError("Output already exists")
    with tempfile.TemporaryDirectory(prefix="pt-release-", dir=args.out.parent) as temporary:
        root = Path(temporary) / "pt-network-codebook"
        root.mkdir()
        names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
        for name in filter(None, names):
            source = ROOT / name
            if not source.is_file() or any(part in {".git", ".state", ".venv", "node_modules", "__pycache__"} for part in source.parts):
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        shutil.copytree(args.models, root / "models")
        if verify_models(root / "models") != model_digest:
            raise ValueError("Model changed while packaging")
        record = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "source_state": "working tree snapshot; file hashes are authoritative",
                  "model_manifest_sha256": model_digest, "images": {}}
        if args.site_image:
            for name, tag in [("site", args.site_image), ("inference", args.inference_image)]:
                image = json.loads(subprocess.check_output(["docker", "image", "inspect", tag], text=True))[0]
                record["images"][name] = {"tag": tag, "id": image["Id"], "architecture": image["Architecture"]}
            subprocess.run(["docker", "save", "-o", str(root / "images.tar"), args.site_image, args.inference_image], check=True)
            record["images_sha256"] = digest(root / "images.tar")
        record["files_sha256"] = {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob("*")) if path.is_file()}
        (root / "release.json").write_text(json.dumps(record, indent=2) + "\n")
        with tarfile.open(args.out, "w:gz", compresslevel=1) as archive:
            archive.add(root, arcname=root.name)
    print(json.dumps({"file": str(args.out.resolve()), "sha256": digest(args.out), "bytes": args.out.stat().st_size,
                      "model_manifest_sha256": model_digest, "prebuilt_images": bool(args.site_image)}))


if __name__ == "__main__":
    main()
