"""Load the original SHA-verified codebook checkpoint with its frozen source classes."""
from __future__ import annotations
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "runs/codebook_runtime"
FROZEN_CODE_COMMIT = "86d709d"
class LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("experiments.fingerprint_"):
            module = "experiments.multiday." + module.removeprefix("experiments.fingerprint_")
        if module.startswith("experiments.multiday_gain"):
            module = module.replace("experiments.multiday_gain", "experiments.multiday.gain")
        return super().find_class(module, name)

def archived_source(work=WORK):
    root = Path(work) / "model_code"
    if not (root / "experiments/overnight/model.py").exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = Path(work) / "model_source.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "archive", FROZEN_CODE_COMMIT, "experiments/multiday", "experiments/overnight"],
                           cwd=ROOT, stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(root, filter="data")
    import experiments
    path = str(root / "experiments")
    if path not in experiments.__path__:
        experiments.__path__.insert(0, path)
    sys.path.insert(0, str(ROOT / "scoreboard"))
    os.environ["PT_ML_ROOT"] = str(ROOT / "PT_PROJECT_ML")
    return root

def clear_window_cache(model, work=WORK):
    """Original caches sometimes omit dataset identity; never reuse old 'test' features."""
    for attribute in ("_parts_cache", "_evaluation_cache", "_behavior_cache", "_encoded", "_fan"):
        if hasattr(model, attribute):
            setattr(model, attribute, {})
    if isinstance(getattr(model, "cache", None), str):
        model.cache = str(Path(work) / "fingerprint_cache")
    for name in ("base",):
        nested = getattr(model, name, None)
        if nested is not None:
            clear_window_cache(nested, work)

def parameters(name):
    path = ROOT / "scoreboard/submissions" / name / "params.json"
    return json.loads(path.read_text()) if path.exists() else {}

def restore_native_classes(model):
    """Keep checkpoint state but compile by-value legacy classes on this Python.

    Cloudpickle can deserialize older CPython bytecode without rejecting it;
    invoking those functions on Python 3.14 can segfault. Use the original
    repository implementations and retain all learned tensors and statistics.
    """
    bag = importlib.import_module("experiments.multiday.bag")
    expanded = importlib.import_module("experiments.multiday.expanded_data")
    temporal = importlib.import_module("temporal_encoder")
    native = {"BagHead": bag.BagHead, "BagNetwork": bag.BagNetwork,
              "BagConfig": bag.BagConfig, "ExpandedBank": expanded.ExpandedBank}
    seen = set()
    def visit(value):
        if id(value) in seen or not hasattr(value, "__dict__"):
            return
        seen.add(id(value))
        cls = type(value)
        if cls.__module__ == "__main__" and cls.__name__ in native:
            value.__class__ = native[cls.__name__]
        elif cls.__module__ == "temporal_encoder" and cls.__name__ == "Encoder":
            value.__class__ = type(temporal._encoder(value.shortcut.in_features))
        for key in ("base", "head", "bank", "net", "config"):
            if hasattr(value, key):
                visit(getattr(value, key))
    visit(model)

def load_model(name, work=WORK, *, checkpoint=None):
    if name != "multiday_codebook":
        raise ValueError("Only the original multiday_codebook is supported")
    checkpoint = Path(checkpoint) if checkpoint is not None else ROOT / "PT_PROJECT_ML/fingerprint_codebook_recent/final/model.pkl"
    with checkpoint.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != parameters(name)["checkpoint_sha256"]:
        raise ValueError("Codebook checkpoint differs from its published SHA-256")
    archived_source(work)
    with checkpoint.open("rb") as stream:
        model = LegacyUnpickler(stream).load()
    restore_native_classes(model)
    clear_window_cache(model, work)
    return model
