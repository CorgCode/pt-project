"""Run an independent sweep on the LANL windows already available on disk."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

from experiments.train85 import DEFAULT_DISK, announce, day_window, evaluate_window, read_json, save_json

FIT = tuple(f"test_day{day:02d}" for day in range(3, 14))
DEV = {"test_day14": "test", "test_day15": "test_day15", "test_day16": "test_day16"}
RECIPES = (
    ("graph-baseline", "GCN · контроль", {"architecture": "gcn", "epochs": 6},
     ((1.0, 1.5, 1.0),)),
    ("gated-contrastive", "GCN · контрастивное обучение",
     {"architecture": "gated_graph", "epochs": 18, "identity_weight": 0.2, "link_weight": 0.15},
     ((1.0, 1.4, 1.1), (1.25, 1.65, 0.85))),
    ("mlp-future", "MLP · прогноз контактов",
     {"architecture": "mlp", "epochs": 24, "identity_weight": 0.12, "link_weight": 0.25,
      "code_dim": 96, "tau": 0.65},
     ((1.0, 1.6, 1.0), (1.3, 1.7, 0.85))),
    ("behavior-future", "GCN · поведение и новые контакты",
     {"architecture": "gated_graph", "epochs": 36, "identity_weight": 0.04,
      "link_weight": 0.25, "code_dim": 96, "tau": 0.56},
     ((2.3, 1.15, 0.65), (1.8, 1.8, 0.9))),
)


def describe_recipes() -> list[dict]:
    return [{"name": name, "label": label, "epochs": config["epochs"]}
            for name, label, config, _ in RECIPES]


def run(work: Path, references: Path, threads: int) -> None:
    import torch

    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.infer import export, load_checkpoint
    from methods.mdtgr.train import TrainConfig, train

    torch.set_num_threads(threads)
    out = work / "local"
    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    state = read_json(status) if status.is_file() else {"results": []}
    state.update(fit_days=list(range(3, 14)), dev_days=[14, 15, 16], recipes=describe_recipes())
    shards = ShardSet(work / "history" / "shards", cache_size=3)
    for name, label, config, profiles in RECIPES[len(state["results"]):]:
        folder = out / name
        folder.mkdir(exist_ok=True)
        saved = folder / "result.json"
        if not saved.is_file():
            state.update(phase="training", candidate=name)
            save_json(status, state)
            cfg = TrainConfig(episodes=list(FIT), anchors=384, random_weights=True, **config)
            if not (folder / "history.json").is_file():
                epochs: list[dict] = []

                def update(row: dict) -> None:
                    epochs.append(row)
                    save_json(folder / "progress.json", {"epochs": cfg.epochs, "history": epochs})

                announce(f"Локальный подбор · {label} · {cfg.epochs} эпох")
                train(shards, cfg, folder, holdout_start=day_window(14)[0], on_epoch=update)
            state["phase"] = "scoring"
            save_json(status, state)
            model = load_checkpoint(folder / "last.pt")
            trials = []
            for index, weights in enumerate(profiles):
                trial_path = folder / f"weights-{index}.json"
                if trial_path.is_file():
                    trials.append(read_json(trial_path))
                    continue
                vectors = export(shards, model, folder / f"vectors-{index}", weights, windows=list(DEV))
                by_day = {}
                for window, key in DEV.items():
                    result = evaluate_window(vectors["train"], vectors[window], references / key,
                                             references / "validation", key, include_diagnostics=False)
                    by_day[window] = result
                    announce(f"Локальный подбор · {label} · день {window[-2:]} · Score {result['score']:.2f}")
                score = sum(day["score"] for day in by_day.values()) / len(by_day)
                trial = {"score": score, "weights": weights, "by_day": by_day}
                save_json(trial_path, trial)
                trials.append(trial)
            best = max(trials, key=lambda trial: trial["score"])
            save_json(saved, {"name": name, "label": label, "epochs": cfg.epochs, **best, "trials": trials})
        state["results"].append(read_json(saved))
        state["best"] = max(state["results"], key=lambda row: row["score"])
        state["phase"] = "between"
        save_json(status, state)
        announce(f"Локальный подбор · лидер {state['best']['label']} · Score {state['best']['score']:.2f}")
    state["phase"] = "complete"
    save_json(status, state)


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not (args.work / "history" / "shards" / "manifest.json").is_file():
        parser.error("нет исторических срезов")
    with (args.work / "local.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("локальный подбор уже идёт")
        try:
            run(args.work, args.references, args.threads)
        except Exception as exc:
            status = args.work / "local" / "status.json"
            if status.is_file():
                save_json(status, {**read_json(status), "phase": "error", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
