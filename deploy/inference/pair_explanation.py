"""Contrastive group SHAP of the frozen encoder's pair cosine and retrieval margin.

Each player is a complete direction/protocol traffic channel, not an embedding
coordinate. Background traffic comes from one explicitly identified reference
device in the same window. No surrogate is fitted and no model is retrained.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

PROTOCOLS = ("TCP", "UDP", "ICMP", "OTHER")
LABELS = [f"{direction} {protocol}" for direction in ("Исходящий", "Входящий")
          for protocol in ("TCP", "UDP", "ICMP", "другой трафик")]


def protocol(value):
    value = str(value).strip().upper()
    return {"6": "TCP", "17": "UDP", "1": "ICMP", "58": "ICMP", "ICMPV6": "ICMP"}.get(
        value, value if value in PROTOCOLS else "OTHER")


def channels(flows, host):
    """Partition every incident row once, including self-flows in outgoing."""
    direction = np.where(flows.src.astype(str).eq(host), 0,
                         np.where(flows.dst.astype(str).eq(host), 1, -1))
    protocols = flows.proto.map(protocol).map(dict(zip(PROTOCOLS, range(4)))).to_numpy()
    return np.where(direction < 0, -1, direction * 4 + protocols)


def traffic_summary(flows, host):
    groups = channels(flows, host)
    rows = []
    for index, label in enumerate(LABELS):
        part = flows.loc[groups == index]
        outgoing = index < 4
        sent = "bytes" if outgoing else "resp_bytes"
        received = "resp_bytes" if outgoing else "bytes"
        rows.append({"key": index, "label": label, "protocol": PROTOCOLS[index % 4],
                     "direction": "outgoing" if outgoing else "incoming", "flows": len(part),
                     "sent_bytes": float(part[sent].sum()), "received_bytes": float(part[received].sum()),
                     "packets": float(part["packets"].sum() + part["resp_packets"].sum()),
                     "peers": int(part["dst" if outgoing else "src"].nunique())})
    return rows


def reference_host(flows, hosts, first, second):
    """Choose an actual medoid-like device, independently of model scores."""
    candidates = sorted(set(hosts) - {first, second})
    if not candidates:
        raise ValueError("At least three observed source-cohort hosts are required")
    descriptors = np.array([[item["flows"] for item in traffic_summary(flows, host)] for host in candidates])
    transformed = np.log1p(descriptors)
    center = np.median(transformed, axis=0)
    distances = np.sum((transformed - center) ** 2, axis=1)
    return candidates[int(np.argmin(distances))]


class PairGame:
    def __init__(self, adapter, prepared, first, second, *, reference=None, progress=None):
        self.adapter = adapter
        self.flows, self.hosts, self.start, self.end = prepared
        if first == second or not {first, second} <= set(self.hosts):
            raise ValueError("Select two different observed hosts")
        self.first, self.second = first, second
        self.reference = reference or reference_host(self.flows, self.hosts, first, second)
        if self.reference not in self.hosts or self.reference in (first, second):
            raise ValueError("Reference must be another observed host")
        groups = channels(self.flows, first)
        reference_groups = channels(self.flows, self.reference)
        self.context = self.flows.loc[groups < 0].copy()
        self.actual = [self.flows.loc[groups == index].copy() for index in range(8)]
        self.background = []
        for index in range(8):
            part = self.flows.loc[reference_groups == index].copy()
            for name in ("src", "dst"):
                part[name] = part[name].astype(str).replace(self.reference, first)
            self.background.append(part)
        self.cache = {}
        self.active = [index for index in range(8)
                       if not (self.actual[index].empty and self.background[index].empty)]
        self.calls = 0
        self.progress = progress
        self.original_rows = None
        self.ranking = None
        self.runner = None
        self.original = self._encode(self.flows)
        a = self.original[first]
        self.ranking = sorted(({"id": host, "cosine": float(a @ vector)}
                              for host, vector in self.original.items() if host != first),
                             key=lambda row: (-row["cosine"], row["id"]))
        self.runner = next(row["id"] for row in self.ranking if row["id"] != second)
        self.full_key = sum(1 << index for index in self.active)
        self.cache[self.full_key] = self._outputs(self.original)

    def _encode(self, flows):
        items = self.adapter.infer((flows, self.hosts, self.start, self.end))
        if self.original_rows is None:
            self.original_rows = items
        self.calls += 1
        if self.progress:
            self.progress(self.calls, 2 ** len(self.active))
        if [item["id"] for item in items] != list(self.hosts):
            raise ValueError("Encoder changed the fixed query population")
        result = {}
        for item in items:
            vector = np.asarray(item["v"], dtype=float)
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
                raise ValueError("Undefined cosine in a counterfactual observation")
            result[item["id"]] = vector / norm
        return result

    def _outputs(self, vectors):
        a = vectors[self.first]
        similarity = float(a @ vectors[self.second])
        return np.array([similarity, similarity - float(a @ vectors[self.runner])])

    def predict(self, masks):
        import pandas as pd
        output = []
        for mask in np.asarray(masks):
            if len(mask) != 8 or not np.isin(mask, [0, 1]).all():
                raise ValueError("Expected eight binary channel switches")
            key = sum(int(mask[index]) << index for index in self.active)
            if key not in self.cache:
                parts = [self.actual[index] if value else self.background[index] for index, value in enumerate(mask)]
                counterfactual = pd.concat([self.context, *parts], ignore_index=True)
                self.cache[key] = self._outputs(self._encode(counterfactual))
            output.append(self.cache[key])
        return np.array(output)


def explain_pair(adapter, prepared, first, second, *, reference=None, progress=None):
    import shap
    game = PairGame(adapter, prepared, first, second, reference=reference, progress=progress)
    explainer = shap.ExactExplainer(game.predict, np.zeros((1, 8)), feature_names=LABELS)
    explanation = explainer(np.ones((1, 8)), max_evals=256)
    values = np.asarray(explanation.values)[0]
    baseline = np.asarray(explanation.base_values)[0]
    actual = game.cache[game.full_key]
    residual = actual - baseline - values.sum(axis=0)
    if not np.allclose(residual, 0, atol=1e-8, rtol=0):
        raise ValueError("SHAP additivity check failed")
    rank = next(index + 1 for index, row in enumerate(game.ranking) if row["id"] == second)
    payload = {"schema": "pair-shap/1", "method": "exact_group_shap", "explainer": "shap.ExactExplainer",
               "explainer_version": shap.__version__, "background_size": 1, "model": dict(adapter.metadata),
               "a": first, "b": second, "reference": game.reference, "runner": game.runner,
               "rank": rank, "ranking": game.ranking, "population": list(game.hosts),
               "embeddings": game.original_rows,
               "background_policy": "one observed median-profile reference device, same window; only A's traffic replaced",
               "masking": "eight complete direction/protocol traffic channels; other traffic, hosts and window fixed",
               "model_calls": game.calls, "group_count": 8,
               "outputs": {name: {"base_value": float(baseline[index]), "value": float(actual[index]),
                                  "additivity_error": float(residual[index]),
                                  "contributions": [{"key": group, "label": label, "value": float(values[group, index])}
                                                    for group, label in enumerate(LABELS)]}
                           for index, name in enumerate(("pair_cosine", "nearest_margin"))},
               "traffic": {"a": traffic_summary(game.flows, first), "b": traffic_summary(game.flows, second),
                           "reference": traffic_summary(game.flows, game.reference)},
               "note": "Group contributions relative to this reference traffic; not causal effects or independent per-field importances."}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload
