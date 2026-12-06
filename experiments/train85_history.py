"""Pretraining from LANL days 02–16 already prepared on disk."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiments.train85 import announce, day_window, read_json, save_json

DAYS = tuple(range(3, 17))
EPISODES = [f"test_day{day:02d}" for day in DAYS]
SAMPLE_STEP = 4
EPOCHS = 12


def historical_windows(root: Path) -> dict[str, tuple[Path, str, dict]]:
    """Locate canonical windows without reading the archived flows again."""
    source = root / "late_test" / "processed"
    baseline = read_json(source / "manifest.json")
    if (baseline["windows"]["train"]["start"], baseline["windows"]["train"]["end"]) != (126000, 129600):
        raise ValueError("Не совпадает исходное окно дня 02")
    found = {"train": (source, "train", baseline["windows"]["train"])}
    wanted = {day_window(day): f"test_day{day:02d}" for day in DAYS}
    for home in (source, root / "multiday" / "processed",
                 *sorted((root / "fingerprint_aligned" / "history").glob("day*")),
                 *(root / name for name in ("fingerprint_memory/day10", "fingerprint_memory/day11",
                                             "fingerprint_expanded/day12", "fingerprint_recent/day13"))):
        manifest = home / "manifest.json"
        if not manifest.is_file():
            continue
        meta = read_json(manifest)
        if not meta.get("real_lanl_declared") or meta.get("cohort", {}).get("policy") != "train_only":
            continue
        for key, info in meta["windows"].items():
            name = wanted.get((info["start"], info["end"]))
            if name and (home / "flows" / f"{key}.csv").is_file():
                found.setdefault(name, (home, key, info))
    if missing := set(EPISODES) - set(found):
        raise FileNotFoundError(f"Отсутствуют подготовленные окна: {', '.join(sorted(missing))}")
    return found


def sample_flows(source: Path, dest: Path) -> None:
    partial = dest.with_suffix(".part")
    with partial.open("w", encoding="utf-8") as stream:
        for i, chunk in enumerate(pd.read_csv(source, chunksize=200_000, dtype=str, keep_default_na=False)):
            chunk.iloc[::SAMPLE_STEP].to_csv(stream, index=False, header=i == 0)
    partial.replace(dest)


def prepare_history(root: Path, directory: Path) -> None:
    manifest = directory / "manifest.json"
    if manifest.is_file():
        return
    found = historical_windows(root)
    flows = directory / "flows"
    flows.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(found["train"][0] / "cohort.csv", dtype={"host_id": str}).set_index("host_id")
    cohort = base[["events_train"]].copy()
    for name, (source, key, info) in found.items():
        announce(f"Исторические данные: {name}")
        if name != "train":
            table = pd.read_csv(source / "cohort.csv", dtype={"host_id": str}).set_index("host_id")
            if set(table.index) != set(cohort.index):
                raise ValueError(f"{source}: историческая когорта не совпадает с исходной")
            cohort[f"evaluable_{name}"] = table[f"evaluable_{key}"].reindex(cohort.index)
        dest = flows / f"{name}.csv"
        if not dest.is_file():
            sample_flows(source / "flows" / f"{key}.csv", dest)
    cohort.to_csv(directory / "cohort.csv")
    save_json(manifest, {"windows": {name: info for name, (_, _, info) in found.items()},
                         "sample_step": SAMPLE_STEP})


def pretrain(work: Path, root: Path, threads: int) -> None:
    import torch

    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.shards import build_shards
    from methods.mdtgr.train import TrainConfig, train

    torch.set_num_threads(threads)
    out = work / "history"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "history.json").is_file():
        return
    progress = {"phase": "history-data", "epochs": EPOCHS, "history": []}
    save_json(out / "progress.json", progress)
    prepare_history(root, out / "processed")
    shard_dir = out / "shards"
    if not (shard_dir / "manifest.json").is_file():
        announce("Строю исторические срезы MD-TGR")
        build_shards(out / "processed", shard_dir)
    progress["phase"] = "history-training"
    save_json(out / "progress.json", progress)
    shards = ShardSet(shard_dir, cache_size=3)
    config = TrainConfig(episodes=EPISODES, epochs=EPOCHS, anchors=384, random_weights=True,
                         architecture="gated_graph", identity_weight=0.15, link_weight=0.15)

    def update(record: dict) -> None:
        progress["history"].append(record)
        save_json(out / "progress.json", progress)

    train(shards, config, out, holdout_start=day_window(17)[0], on_epoch=update)
    progress["phase"] = "history-ready"
    save_json(out / "progress.json", progress)


def initializer(work: Path, destination):
    """Transfer learned dense layers and match embedding rows by their vocabulary."""
    import torch

    from methods.mdtgr.dataset import ShardSet

    folder = work / "history"
    pretraining = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    weights = pretraining["model"]["weights"]
    origin = ShardSet(folder / "shards", cache_size=1)
    vocabularies = {
        "bag_out.embedding.weight": (origin.partners, destination.partners),
        "bag_in.embedding.weight": (origin.partners, destination.partners),
        "bag_service.embedding.weight": (origin.services, destination.services),
        "code.weight": (origin.hosts, destination.hosts),
    }

    def initialize(model) -> None:
        with torch.no_grad():
            for key, parameter in model.state_dict().items():
                if key not in weights or key.startswith("input_lin."):
                    continue
                prior = weights[key]
                if key not in vocabularies:
                    if prior.shape == parameter.shape:
                        parameter.copy_(prior)
                    continue
                if prior.shape[1] != parameter.shape[1]:
                    continue
                old_names, new_names = vocabularies[key]
                lookup = {name: i for i, name in enumerate(old_names)}
                overlap = [(i, lookup[name]) for i, name in enumerate(new_names) if name in lookup]
                if overlap:
                    dest, source = map(torch.tensor, zip(*overlap))
                    parameter.index_copy_(0, dest, prior[source])

    return initialize
