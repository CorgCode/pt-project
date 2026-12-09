"""Record the executed code and runtime without substituting model outputs."""
import hashlib
import os
from pathlib import Path
import platform


def runtime(adapter):
    import shap
    import torch
    root = Path(__file__).resolve().parents[2]
    paths = ["deploy/inference/codebook.py", "deploy/inference/codebook_runtime.py",
             "deploy/inference/pair_explanation.py", "deploy/inference/provenance.py",
             "scoreboard/temporal_encoder.py"]
    devices, dtypes, seen = set(), set(), set()

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                devices.add(str(parameter.device))
                dtypes.add(str(parameter.dtype))
            return
        for key in ("base", "head", "bank", "net", "model", "encoder"):
            child = getattr(value, key, None)
            if child is not None:
                visit(child)

    visit(getattr(adapter, "model", None))
    return {"platform": platform.system(), "architecture": platform.machine(),
            "torch": str(torch.__version__), "shap": shap.__version__,
            "device": sorted(devices), "dtype": sorted(dtypes),
            "git_commit": os.getenv("PT_BUILD_COMMIT", "unknown"),
            "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths},
            "threads": torch.get_num_threads()}
