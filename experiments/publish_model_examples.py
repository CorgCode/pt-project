"""Publish only complete, verified, real full-slice calculations to the static gallery."""
import argparse
import hashlib
import json
from pathlib import Path

from app.operator.explanations import validate_explanation


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    gallery = args.assets / "examples"
    gallery.mkdir(parents=True, exist_ok=True)
    catalogue, shared = [], None
    for index in range(1, 13):
        results = {}
        for scheme in ("protocol", "service"):
            result = json.loads((args.results / f"{index:02d}-{scheme}.json").read_text())
            validate_explanation(result, {"a": result["a"], "b": result["b"], "digest": result["input_sha256"], "grouping": scheme})
            calc = result["calculation"]
            if (calc["status"] != "REAL" or calc["input_records"] != 10000 or calc["input_hosts"] != 118
                    or result["data_window"]["days"] != [90] or result["background_size"] != 5):
                raise ValueError("Only real, complete day-90 examples can be published")
            if shared is None:
                shared = result["embeddings"]
            if result["embeddings"] != shared:
                raise ValueError("Examples must use the same full-observation vectors")
            results[scheme] = result
        base, service = results["protocol"], results["service"]
        if (base["background_hosts"] != service["background_hosts"] or base["a"] != service["a"] or base["b"] != service["b"]):
            raise ValueError("Grouping pair or background differs")
        if index == 1:
            protocol_path, service_path = "leader-day90-pair.json", "leader-day90-service.json"
        else:
            protocol_path, service_path = f"examples/{index:02d}-protocol.json", f"examples/{index:02d}-service.json"
        sidecar = {"base_sha256": base["sha256"], "result": {key: value for key, value in service.items()
                   if key not in {"embeddings", "population", "ranking"}}}
        if {**base, **sidecar["result"]} != service:
            raise ValueError("Sidecar cannot reproduce the service result")
        write(args.assets / protocol_path, base)
        write(args.assets / service_path, sidecar)
        catalogue.append({"id": str(index), "a": base["a"], "b": base["b"],
                          "label": f"{base['a']} → {base['b']}",
                          "protocol": "/model/assets/" + protocol_path,
                          "service": "/model/assets/" + service_path,
                          "distance": base["outputs"]["pair_distance"]["value"],
                          "margin": base["outputs"]["nearest_margin"]["value"],
                          "clusters": base["example"]["clusters"],
                          "status": "REAL", "input_sha256": base["input_sha256"]})
    index = {"schema": "model-examples/1", "default": "1", "examples": catalogue,
             "days": [90], "flows": 10000, "hosts": 118,
             "note": "Computed by the original checkpoint; both grouping schemes include distance and nearest-neighbor margin."}
    write(gallery / "index.json", index)
    if (gallery / "day90.csv").exists():
        from experiments.export_observed_traffic import export
        export(gallery / "day90.csv", args.assets)
    print(json.dumps({"status": "MANUAL", "operation": "verified packaging of real model results",
                      "examples": len(catalogue), "explanations": 24, "sidecar_scheme": "base_sha256/result"}))


if __name__ == "__main__":
    main()
