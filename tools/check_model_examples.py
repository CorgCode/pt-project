"""Validate shipped evidence and the full CSV; this check does not run the model."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checked(path):
    data = json.loads(path.read_text())
    expected = data["sha256"]
    payload = {key: value for key, value in data.items() if key != "sha256"}
    assert hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == expected, path
    return data


def main():
    assets = ROOT / "noomo-ui/model/assets"
    catalogue = json.loads((assets / "examples/index.json").read_text())
    source = assets / "examples/day90.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open() as stream:
        flows = list(csv.DictReader(stream))
    hosts = {row[key] for row in flows for key in ("src", "dst")}
    assert len(flows) == 10000 and len(hosts) == 118
    assert {int(float(row["ts"]) // 86400) + 1 for row in flows} == {90}
    assert len(catalogue["examples"]) == 12
    observed_path = ROOT / "noomo-ui" / catalogue["observed_traffic"]["url"].lstrip("/")
    observed = json.loads(observed_path.read_text())
    assert hashlib.sha256(observed_path.read_bytes()).hexdigest() == catalogue["observed_traffic"]["sha256"]
    assert observed["input_sha256"] == digest and observed["status"] == "MANUAL"
    assert observed["records"] == 10000 and observed["hosts"] == 118 and observed["days"] == [90]
    from collections import Counter
    counts = Counter(host for row in flows for host in {row["src"], row["dst"]})
    for scheme in ("protocol", "service"):
        assert set(observed["groupings"][scheme]) == hosts
        for host, rows in observed["groupings"][scheme].items():
            assert [row["key"] for row in rows] == list(range(8))
            assert sum(row["flows"] for row in rows) == counts[host]
            assert all(row["direction"] == ("outgoing" if row["key"] < 4 else "incoming") for row in rows)
            assert all(math.isfinite(row[field]) and row[field] >= 0 for row in rows
                       for field in ("flows", "sent_bytes", "received_bytes", "packets", "peers"))
    for entry in catalogue["examples"]:
        base = checked(ROOT / "noomo-ui" / entry["protocol"].lstrip("/"))
        side = json.loads((ROOT / "noomo-ui" / entry["service"].lstrip("/")).read_text())
        assert side["base_sha256"] == base["sha256"]
        assert not {"embeddings", "population", "ranking"} & side["result"].keys()
        service = {**base, **side["result"]}
        for scheme, data in [("protocol", base), ("service", service)]:
            payload = {key: value for key, value in data.items() if key != "sha256"}
            assert hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == data["sha256"]
            assert data["grouping"] == scheme and data["input_sha256"] == digest
            assert data["background_size"] == len(data["background_hosts"]) == 5
            assert set(data["population"]) == hosts
            assert data["model"]["checkpoint_sha256"] == "a1c4bfa15ed0c227aefd981f59b87769aece146efb232da90617e4f561b10211"
            assert data["calculation"]["status"] == "REAL" and data["calculation"]["input_records"] == 10000
            assert data["calculation"]["runtime"]["device"] == ["cpu"]
            assert data["example"]["cluster_count"] == 3
            assert data["example"]["clusters"] == entry["clusters"]
            for role in ("a", "b"):
                assert observed["groupings"][scheme][data[role]] == data["traffic"][role]
            assert len(observed["groupings"][scheme][data["runner"]]) == 8
            for output in data["outputs"].values():
                assert len(output["contributions"]) == 8
                assert abs(output["base_value"] + sum(row["value"] for row in output["contributions"]) - output["value"]) < 1e-8
            items = {row["id"]: row for row in data["embeddings"]}
            first = items[data["a"]]
            scores = {host: sum(x*y for x,y in zip(first["v"], item["v"], strict=True)) / (first["norm"]*item["norm"])
                      for host,item in items.items() if host != data["a"]}
            ranking = sorted(scores, key=lambda host: (-scores[host], host))
            assert ranking[0] == data["b"] and ranking[1] == data["runner"]
            assert abs(1-scores[data["b"]]-data["outputs"]["pair_distance"]["value"]) < 1e-8
            assert abs(scores[data["b"]]-scores[data["runner"]]-data["outputs"]["nearest_margin"]["value"]) < 1e-8
    print("MANUAL verification: 12 pairs / 24 explanations; hashes, sidecars, ranking, additivity and full day90 CSV PASS. No model execution in this check.")


if __name__ == "__main__":
    main()
