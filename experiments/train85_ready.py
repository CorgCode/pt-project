"""Train on the newest contiguous LANL days already present on disk."""
from __future__ import annotations

import argparse
import fcntl
import subprocess
from pathlib import Path

from experiments.train85 import (DEFAULT_DISK, MIRROR, SOURCE_DAY, announce, data_caches, day_window,
                                 evaluate_window, read_json, save_json)
from pipeline.windows import PipelineConfig

RECIPES = (
    ("gcn-history", "GCN с предобучением", "gated_graph", 16, True, 0.15),
    ("gcn-donors", "GCN с прогнозом соседей", "gated_graph", 24, True, 0.30),
    ("mlp-history", "MLP с предобучением", "mlp", 24, True, 0.12),
)


def ready_days(raw: Path) -> list[int]:
    days = []
    for day in range(SOURCE_DAY, 87):
        if not (raw / f"netflow_day-{day:02d}.bz2").is_file():
            break
        days.append(day)
    return days


def clip_archive(source: Path, dest: Path, start: int, end: int) -> None:
    """Keep a time slice and let the canonical pipeline validate its records."""
    if dest.is_file():
        return
    announce(f"Готовые данные · извлекаю окно из {source.name}")
    partial = dest.with_suffix(".part")
    with partial.open("wb") as output:
        with subprocess.Popen(["bzip2", "-dc", str(source)], stdout=subprocess.PIPE) as unpack:
            with subprocess.Popen(["awk", "-F,", f"$1 >= {start} && $1 < {end}"],
                                  stdin=unpack.stdout, stdout=subprocess.PIPE) as select:
                unpack.stdout.close()
                compress = subprocess.run(["bzip2", "-c"], stdin=select.stdout, stdout=output)
                select.stdout.close()
                if any((compress.returncode, select.wait(), unpack.wait())):
                    raise OSError(f"Не удалось обработать {source.name}")
    partial.replace(dest)


def prepare_ready(work: Path, out: Path, days: list[int]):
    from pipeline.prepare import prepare

    start, end = day_window(days[0])
    windows = {"train": (start, end), "validation": (end, end + 1800)}
    windows.update({f"test_day{day:02d}": day_window(day) for day in days[1:-1]})
    windows["test"] = day_window(days[-1])
    config = PipelineConfig(windows, min_events_per_window=300)
    cache = work / "ready" / "raw-windows"
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for day in days:
        name = f"netflow_day-{day:02d}.bz2"
        source = work / "raw" / name
        dest = cache / name
        lo, hi = day_window(day)
        clip_archive(source, dest, lo, hi + (1800 if day == days[0] else 0))
        paths.append(dest)
    processed = out / "processed"
    if not (processed / "manifest.json").is_file():
        prepare(paths, config, processed, chunksize=180_000, data_kind="lanl",
                source_note=f"{MIRROR}; prefiltered to the declared ready-day intervals",
                on_input=lambda path: announce(f"Готовые данные · проверяю срез {path.name}"))
    return processed, config.ordered


def train_ready(work: Path, out: Path, status: Path, state: dict, processed: Path, names: list[str]) -> None:
    import torch
    from threadpoolctl import threadpool_limits

    from experiments.train85_history import initializer
    from methods.mdtgr.infer import export, load_checkpoint
    from methods.mdtgr.train import TrainConfig, train

    torch.set_num_threads(2)
    state["phase"] = "building"
    save_json(status, state)
    shards, refs = data_caches(processed, out, names, ["validation", "test"])
    episodes = [name for name in names if name.startswith("test_day")]
    results = state["results"]
    completed = {row["name"] for row in results}
    with threadpool_limits(limits=2):
        for key, label, architecture, epochs, use_history, donor_weight in RECIPES:
            if key in completed:
                continue
            folder = out / key
            folder.mkdir(exist_ok=True)
            state.update(phase="training", candidate=label, epoch=0, epochs=epochs)
            save_json(status, state)
            weights = (1.0, 1.4, 1.1)
            config = TrainConfig(episodes=episodes, architecture=architecture, epochs=epochs, anchors=384,
                                 weights=weights, random_weights=True, identity_weight=.15,
                                 donor_weight=donor_weight, link_weight=.15)
            checkpoint = folder / "last.pt"
            if not (folder / "history.json").is_file():
                history = []

                def update(record: dict) -> None:
                    history.append(record)
                    state["epoch"] = record["epoch"]
                    save_json(folder / "progress.json", {"epochs": epochs, "history": history})
                    save_json(status, state)

                announce(f"Готовые данные · {label} · {epochs} эпох")
                init = initializer(work, shards) if use_history else None
                train(shards, config, folder, holdout_start=day_window(state["dev"])[0],
                      initialize=init, on_epoch=update)
            state["phase"] = "scoring"
            save_json(status, state)
            vectors = export(shards, load_checkpoint(checkpoint), folder / "vectors", weights, windows=["test"])
            result = evaluate_window(vectors["train"], vectors["test"], refs / "test", refs / "validation",
                                     f"test_day{state['dev']}", include_diagnostics=False)
            results.append({"name": key, "label": label, "epochs": epochs, **result})
            state["best"] = max(results, key=lambda row: row["score"])
            save_json(status, state)
            announce(f"Готовые данные · {label} · день {state['dev']} · Score {result['score']:.2f}")
    state["phase"] = "complete"
    save_json(status, state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_DISK / "PT_PROJECT_ML" / "train85-day90")
    args = parser.parse_args()
    work = args.work
    if not work.is_dir():
        parser.error("рабочий каталог недоступен")
    days = ready_days(work / "raw")
    if len(days) < 3:
        parser.error("нужны три готовых архива")
    ready = work / "ready"
    ready.mkdir(exist_ok=True)
    out = ready / f"through-{days[-1]}"
    out.mkdir(exist_ok=True)
    status = ready / "status.json"
    checkpoint = out / "status.json"
    with (ready / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("прогон на готовых архивах уже запущен")
        state = read_json(checkpoint) if checkpoint.is_file() else {
            "phase": "preparing", "source": days[0], "fit": days[1:-1], "dev": days[-1], "results": [],
            "total": len(RECIPES)}
        save_json(status, state)
        try:
            processed, names = prepare_ready(work, out, days)
            state["phase"] = "queued"
            save_json(status, state)
            with (work / "local.lock").open("a") as compute:
                fcntl.flock(compute, fcntl.LOCK_EX)
                train_ready(work, out, status, state, processed, names)
            save_json(checkpoint, state)
        except Exception as exc:
            state.update(phase="error", error=str(exc))
            save_json(status, state)
            save_json(checkpoint, state)
            raise


if __name__ == "__main__":
    main()
