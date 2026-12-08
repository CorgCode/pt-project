"""Contrastive group SHAP of the frozen encoder's pair cosine and retrieval margin.

Each player is a complete direction/category traffic channel, not an embedding
coordinate. Background traffic comes from an explicit sample of observed reference
devices in the same window. No surrogate is fitted and no model is retrained.
"""
from __future__ import annotations

import hashlib
import json
from time import monotonic

import numpy as np

PROTOCOLS = ("TCP", "UDP", "ICMP", "OTHER")
LABELS = [f"{direction} {protocol}" for direction in ("Исходящий", "Входящий")
          for protocol in ("TCP", "UDP", "ICMP", "другой трафик")]

SERVICE_PORTS = {"53": 0, "88": 0, "389": 0, "636": 0, "445": 0, "135": 0,
                 "123": 0, "137": 0, "138": 0, "139": 0, "161": 0, "162": 0, "427": 0, "514": 0,
                 "80": 1, "443": 1, "8080": 1, "22": 2, "3389": 2, "23": 2}
SERVICE_NAMES = ("Инфраструктура", "Веб", "Удалённый доступ", "Прочее")


def group_labels(grouping):
    if grouping == "protocol":
        return LABELS
    if grouping == "service":
        return [f"{direction} · {category.lower()}" for direction in ("Исх.", "Вх.")
                for category in SERVICE_NAMES]
    raise ValueError("Unknown traffic grouping")


def categories(flows, grouping):
    protocols = flows.proto.map(protocol)
    if grouping == "protocol":
        return protocols.map(dict(zip(PROTOCOLS, range(4)))).to_numpy()
    if grouping == "service":
        # Never turn an anonymized token like Port00443 into the real port 443.
        numbers = flows.dst_port.astype(str).str.strip()
        ports = numbers.map(SERVICE_PORTS).fillna(3).astype(int)
        # IANA: UDP/514 is syslog; TCP/514 is remote shell.
        ports = ports.mask(numbers.eq("514") & protocols.eq("TCP"), 2)
        return ports.where(protocols.isin(("TCP", "UDP")), 3).to_numpy()
    raise ValueError("Unknown traffic grouping")


def protocol(value):
    value = str(value).strip().upper()
    return {"6": "TCP", "17": "UDP", "1": "ICMP", "58": "ICMP", "ICMPV6": "ICMP"}.get(
        value, value if value in PROTOCOLS else "OTHER")


def channels(flows, host, grouping="protocol"):
    """Partition every incident row once, including self-flows in outgoing."""
    direction = np.where(flows.src.astype(str).eq(host), 0,
                         np.where(flows.dst.astype(str).eq(host), 1, -1))
    return np.where(direction < 0, -1, direction * 4 + categories(flows, grouping))


def traffic_summary(flows, host, grouping="protocol"):
    groups = channels(flows, host, grouping)
    rows = []
    for index, label in enumerate(group_labels(grouping)):
        part = flows.loc[groups == index]
        outgoing = index < 4
        sent = "bytes" if outgoing else "resp_bytes"
        received = "resp_bytes" if outgoing else "bytes"
        rows.append({"key": index, "label": label, **({"protocol": PROTOCOLS[index % 4]} if grouping == "protocol" else {"service": SERVICE_NAMES[index % 4]}),
                     "ports": part.dst_port.astype(str).value_counts().head(5).index.tolist(),
                     "direction": "outgoing" if outgoing else "incoming", "flows": len(part),
                     "sent_bytes": float(part[sent].sum()), "received_bytes": float(part[received].sum()),
                     "packets": float(part["packets"].sum() + part["resp_packets"].sum()),
                     "peers": int(part["dst" if outgoing else "src"].nunique())})
    return rows


def reference_hosts(flows, hosts, first, second, count=5):
    """Sample up to five median-profile devices, independently of pair scores."""
    candidates = sorted(set(hosts) - {first, second})
    if not candidates:
        raise ValueError("At least three observed source-cohort hosts are required")
    descriptors = np.array([[item["flows"] for item in traffic_summary(flows, host)] for host in candidates])
    transformed = np.log1p(descriptors)
    center = np.median(transformed, axis=0)
    distances = np.sum((transformed - center) ** 2, axis=1)
    order = np.argsort(distances, kind="stable")
    return [candidates[int(index)] for index in order[:count]]


def reference_host(flows, hosts, first, second):
    return reference_hosts(flows, hosts, first, second, count=1)[0]


class PairGame:
    def __init__(self, adapter, prepared, first, second, *, reference=None, progress=None, original=None, grouping="protocol"):
        self.adapter = adapter
        self.grouping = grouping
        self.flows, self.hosts, self.start, self.end = prepared
        if first == second or not {first, second} <= set(self.hosts):
            raise ValueError("Select two different observed hosts")
        self.first, self.second = first, second
        self.reference = reference or reference_host(self.flows, self.hosts, first, second)
        if self.reference not in self.hosts or self.reference in (first, second):
            raise ValueError("Reference must be another observed host")
        groups = channels(self.flows, first, grouping)
        reference_groups = channels(self.flows, self.reference, grouping)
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
        self.original_rows = None if original is None else original.original_rows
        self.ranking = None
        self.runner = None
        self.original = self._encode(self.flows) if original is None else original.original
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
        return np.array([similarity, similarity - float(a @ vectors[self.runner]), 1 - similarity])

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


    def predict_active(self, masks):
        masks = np.asarray(masks)
        if masks.ndim != 2 or masks.shape[1] != len(self.active) or not np.isin(masks, [0, 1]).all():
            raise ValueError("Expected binary switches for the nonempty channels")
        full = np.zeros((len(masks), 8))
        full[:, self.active] = masks
        return self.predict(full)


def explain_pair(adapter, prepared, first, second, *, reference=None, progress=None, grouping="protocol"):
    started = monotonic()
    labels = group_labels(grouping)
    import shap
    refs = [reference] if reference is not None else reference_hosts(prepared[0], prepared[1], first, second)
    games, estimates = [], []
    calls, total = 0, len(refs) * 256

    def advance(_done, _total):
        nonlocal calls
        calls += 1
        if progress:
            progress(calls, total)

    for host in refs:
        game = PairGame(adapter, prepared, first, second, reference=host, progress=advance, original=games[0] if games else None, grouping=grouping)
        games.append(game)
    total = 1 + sum(2 ** len(game.active) - 1 for game in games)
    if progress:
        progress(calls, total)
    for game in games:
        size = len(game.active)
        explainer = shap.ExactExplainer(game.predict_active, np.zeros((1, size)),
                                        feature_names=[labels[index] for index in game.active])
        estimate = explainer(np.ones((1, size)), max_evals=2 ** size)
        # Preserve stable channel IDs in the API; excluded dummy players have zero contribution.
        expanded = np.zeros((8, 3))
        expanded[game.active] = np.asarray(estimate.values)[0]
        estimates.append((expanded, np.asarray(estimate.base_values)[0]))
    # Shapley linearity: averaging exact per-reference games explains the
    # expected model output over this empirical background sample.
    game = games[0]
    values = np.mean([item[0] for item in estimates], axis=0)
    baseline = np.mean([item[1] for item in estimates], axis=0)
    actual = game.cache[game.full_key]
    residual = actual - baseline - values.sum(axis=0)
    if not np.allclose(residual, 0, atol=1e-8, rtol=0):
        raise ValueError("SHAP additivity check failed")
    rank = next(index + 1 for index, row in enumerate(game.ranking) if row["id"] == second)
    active = sorted({index for game in games for index in game.active})
    payload = {"schema": "pair-shap/1", "method": "exact_group_shap", "explainer": "shap.ExactExplainer",
               "grouping": grouping, "grouping_version": grouping + "-direction-v1",
               "explainer_version": shap.__version__, "background_size": len(refs), "background_hosts": refs, "model": dict(adapter.metadata),
               "a": first, "b": second, "reference": game.reference, "runner": game.runner,
               "rank": rank, "ranking": game.ranking, "population": list(game.hosts),
               "embeddings": game.original_rows,
               "background_policy": "equal-weight observed median-profile reference devices, same window; only A's traffic replaced",
               "masking": "nonempty complete direction/category traffic channels; other traffic, hosts and window fixed",
               "model_calls": calls, "group_count": 8, "active_group_count": len(active), "active_group_keys": active,
               "outputs": {name: {"base_value": float(baseline[index]), "value": float(actual[index]),
                                  "additivity_error": float(residual[index]),
                                  "contributions": [{"key": group, "label": label, "value": float(values[group, index])}
                                                    for group, label in enumerate(labels)]}
                           for index, name in enumerate(("pair_cosine", "nearest_margin", "pair_distance"))},
               "traffic": {"a": traffic_summary(game.flows, first, grouping), "b": traffic_summary(game.flows, second, grouping),
                           "reference": traffic_summary(game.flows, game.reference, grouping),
                           "runner": traffic_summary(game.flows, game.runner, grouping)},
               "traffic_origin": {"status": "MANUAL", "method": "observed NetFlow aggregation; no model inference"},
               "note": "Group contributions relative to this reference traffic; not causal effects or independent per-field importances."}
    summaries = [traffic_summary(game.flows, host, grouping) for host in refs]
    payload["traffic"]["reference"] = [
        {**rows[0], "ports": sorted({port for row in rows for port in row["ports"]})[:8], **{key: float(np.mean([row[key] for row in rows]))
                      for key in ("flows", "sent_bytes", "received_bytes", "packets", "peers")}}
        for rows in zip(*summaries, strict=True)
    ]
    if getattr(adapter, "model", None) is not None:
        from .provenance import runtime
        payload["calculation"] = {
            "status": "REAL", "runtime": runtime(adapter), "seconds": monotonic() - started,
            "input_records": len(prepared[0]), "input_hosts": len(prepared[1]),
            "background_size": len(refs), "active_group_count": len(active),
            "record_shares": {
                name: [row["flows"] / max(1, sum(item["flows"] for item in rows)) for row in rows]
                for name, rows in payload["traffic"].items()},
            "record_shares_denominator": "incident records per host; self-flows counted once as outgoing; reference is mean background counts",
            "output_origins": {
                "pair_cosine": {"value": "cosine of freshly encoded vectors", "contributions": "exact multi-output SHAP"},
                "pair_distance": {"value": "1 - pair_cosine at each counterfactual", "derived_from": "pair_cosine",
                                  "contributions": "exact multi-output SHAP, not copied or rescaled saved contributions"},
                "nearest_margin": {"value": "pair_cosine - cosine(A, fixed runner) at each counterfactual",
                                   "contributions": "exact multi-output SHAP"}}}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload
