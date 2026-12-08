"""Сводка исходного NetFlow для трёхстороннего сравнения; модель не запускается."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from deploy.inference.pair_explanation import traffic_summary


def export(csv, assets):
    raw = csv.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    flows = pd.read_csv(csv, dtype={name: "string" for name in ("src", "dst", "proto", "src_port", "dst_port")})
    hosts = sorted(set(flows.src) | set(flows.dst))
    if len(flows) != 10000 or len(hosts) != 118 or set((flows.ts // 86400 + 1).astype(int)) != {90}:
        raise ValueError("Expected the complete day-90 observation")
    catalogue_path = assets / "examples/index.json"
    catalogue = json.loads(catalogue_path.read_text())
    summaries = {scheme: {host: traffic_summary(flows, host, scheme) for host in hosts}
                 for scheme in ("protocol", "service")}
    for entry in catalogue["examples"]:
        base = json.loads((assets.parent.parent / entry["protocol"].lstrip("/")).read_text())
        service = json.loads((assets.parent.parent / entry["service"].lstrip("/")).read_text())["result"]
        for scheme, result in (("protocol", base), ("service", service)):
            if result["input_sha256"] != digest:
                raise ValueError("Observation differs from SHAP input")
            for key in ("a", "b"):
                if summaries[scheme][result[key]] != result["traffic"][key]:
                    raise ValueError("Observed summaries differ from the saved calculation")
    result = {"schema": "observed-traffic/1", "status": "MANUAL", "input_sha256": digest,
              "origin": "Aggregation of the original CSV using traffic_summary; no model execution or SHAP transformation",
              "records": len(flows), "hosts": len(hosts), "days": [90], "groupings": summaries}
    content = (json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    target = assets / "examples/traffic-day90.json"
    target.write_bytes(content)
    catalogue["observed_traffic"] = {"url": "/model/assets/examples/traffic-day90.json",
                                     "sha256": hashlib.sha256(content).hexdigest(), "input_sha256": digest}
    catalogue_path.write_text(json.dumps(catalogue, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"[MANUAL] Observed traffic: {len(flows)} records, {len(hosts)} hosts, two groupings; existing SHAP files unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    export(args.csv, args.assets)
