"""Train new MD-TGR candidates, accept one on dev, then evaluate frozen test days."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_DISK = Path("/Volumes/KINGSTON")
MIRROR = "https://lanl.ma.ic.ac.uk/data/2017/netflow"
SOURCE_DAY = 70
FIT_DAYS = tuple(range(71, 87))
DEV_DAYS = (87, 88, 89)
EPISODES = [f"test_day{day:02d}" for day in FIT_DAYS]
DEV = [f"test_day{day:02d}" for day in DEV_DAYS]
TEST_DAY = 90
TARGET = 85.0
COLUMNS = ("consistency@10_mean", "link_learned_roc_auc", "partner_new_mrr",
           "pair_roc_auc", "identity_top1")
WEIGHT_PROFILES = {"nominal": (1.0, 1.0, 1.0), "code": (1.0, 1.35, 0.9),
                   "behavior": (1.4, 0.9, 1.15)}
RECIPES = (
    {"name": "contact-mlp", "architecture": "mlp", "epochs": 22, "identity_weight": 0.15,
     "link_weight": 0.15, "weights": (1.0, 1.35, 1.0)},
    {"name": "graph-convolution", "architecture": "gcn", "epochs": 28, "identity_weight": 0.15,
     "link_weight": 0.15, "weights": (1.0, 1.35, 1.0)},
    {"name": "gated-graph", "architecture": "gated_graph", "epochs": 32, "identity_weight": 0.15,
     "link_weight": 0.15, "weights": (1.0, 1.35, 1.0)},
    {"name": "gated-recent", "architecture": "gated_graph", "epochs": 32, "identity_weight": 0.15,
     "link_weight": 0.15, "weights": (1.0, 1.35, 1.0), "history": False},
    {"name": "gated-future", "architecture": "gated_graph", "epochs": 40, "identity_weight": 0.25,
     "link_weight": 0.3, "code_dim": 128, "tau": 0.6, "weights": (1.0, 1.65, 1.25)},
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: dict) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def announce(message: str) -> None:
    print(message, flush=True)


def show_status(work: Path) -> None:
    status = work / "status.json"
    if status.exists():
        announce(status.read_text(encoding="utf-8").rstrip())
        return
    raw = work / "raw"
    partials = sorted(raw.glob("netflow_day-*.bz2.part"))
    days = (SOURCE_DAY, *FIT_DAYS, *DEV_DAYS)
    completed = sum((raw / f"netflow_day-{day:02d}.bz2").is_file() for day in days)
    if partials or completed:
        announce(f"Подготовка архивов · {completed}/{len(days)} в каталоге прогона")
        for path in partials:
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            announce(f"{path.name}: {size / 1024**2:.0f} МиБ")
        return
    announce(f"Прогон ещё не начался · {work}")


def archives(args, days: list[int]) -> list[Path]:
    raw = args.work / "raw"
    raw.mkdir(exist_ok=True)
    locations = [raw, *args.raw_dir]
    if args.disk:
        locations.extend(path for path in args.disk.glob("PT_PROJECT_ML/**/raw") if path.is_dir())
        locations.extend((args.disk / "raw", args.disk / "PT_PROJECT_ML"))
    found, missing = {}, []
    for day in days:
        name = f"netflow_day-{day:02d}.bz2"
        path = next((folder / name for folder in locations
                     if (folder / name).is_file() and (folder / name).stat().st_size > 0), None)
        if path:
            found[day] = path
        else:
            missing.append(day)
    if missing and (args.work / "downloads-paused").is_file():
        raise FileNotFoundError(f"Загрузка остановлена. На диске пока отсутствуют дни {missing}.")
    if missing and not args.fetch_missing:
        raise FileNotFoundError(f"Нет архивов LANL для дней {missing}. Укажите --raw-dir или --fetch-missing.")
    for day in missing:
        if (args.work / "downloads-paused").is_file():
            raise RuntimeError("Загрузка остановлена")
        name = f"netflow_day-{day:02d}.bz2"
        dest = raw / name
        partial = raw / (name + ".part")
        if shutil.disk_usage(raw).free < 3 * 1024**3:
            raise OSError(f"Менее 3 ГиБ свободно в {raw}, загрузка {name} приостановлена")
        announce(f"Загружаю {name} на внешний диск")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "3", "--connect-timeout", "20", "--continue-at", "-",
                        "--output", str(partial), f"{MIRROR}/{name}"], check=True)
        subprocess.run(["bzip2", "-t", str(partial)], check=True)
        partial.replace(dest)
        found[day] = dest
    return [found[day] for day in days]


def day_window(day: int) -> tuple[int, int]:
    start = (day - 1) * 86400 + 45000
    return start, start + 3600


def benchmark_config(final: bool = False):
    from pipeline.windows import PipelineConfig

    train = day_window(SOURCE_DAY)
    windows = {"train": train}
    if final:
        windows["test"] = day_window(TEST_DAY)
    else:
        windows["validation"] = (train[1], train[1] + 1800)
        windows.update({f"test_day{day:02d}": day_window(day) for day in (*FIT_DAYS, *DEV_DAYS[:-1])})
        windows["test"] = day_window(DEV_DAYS[-1])
    return PipelineConfig(windows, min_events_per_window=300)


def prepare_windows(args, folder: Path, final: bool = False) -> tuple[Path, list[str]]:
    from pipeline.prepare import prepare

    folder.mkdir(parents=True, exist_ok=True)
    processed = folder / "processed"
    config = benchmark_config(final)
    days = [SOURCE_DAY, TEST_DAY] if final else [SOURCE_DAY, *FIT_DAYS, *DEV_DAYS]
    manifest = processed / "manifest.json"
    if not manifest.exists():
        inputs = archives(args, days)
        announce(f"Готовлю данные для {folder.name}")
        prepare(inputs, config, processed, data_kind="lanl", source_note=MIRROR,
                on_input=lambda path: announce(f"Читаю {path.name}"))
    if read_json(manifest)["config"] != config.to_dict():
        raise ValueError(f"{manifest}: интервалы или правила когорты изменились")
    return processed, config.ordered


def data_caches(processed: Path, folder: Path, shard_names: list[str],
                reference_names: list[str]):
    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.shards import build_shards
    from pipeline.reference import build_reference

    shard_dir = folder / "shards"
    refs = folder / "reference"
    manifest = shard_dir / "manifest.json"
    if not manifest.exists():
        announce(f"Строю срезы для {folder.name}")
        build_shards(processed, shard_dir, shard_names)
    missing = []
    for name in reference_names:
        info = refs / name / "manifest.json"
        try:
            complete = bool(read_json(info).get("files_sha256"))
        except (FileNotFoundError, json.JSONDecodeError):
            complete = False
        if not complete:
            missing.append(name)
    if missing:
        announce(f"Строю эталоны для {folder.name}: {', '.join(missing)}")
        build_reference(processed, refs, target_windows=missing)
    return ShardSet(shard_dir, cache_size=3), refs


def evaluate_window(source: Path, later: Path, reference: Path, fit: Path, key: str,
                    n_boot: int = 0, *, include_diagnostics: bool = True) -> dict:
    from evaluation import scoreboard
    from evaluation.evaluate import run
    from evaluation.submit import add_identity

    result = run(source, reference, "train85", fit_reference_dir=fit, n_boot=n_boot,
                 include_diagnostics=include_diagnostics)
    add_identity(result, source, later, reference, shared=True, n_boot=n_boot)
    columns = scoreboard.column_scores(result, COLUMNS, key)
    if any(metric not in columns or not math.isfinite(columns[metric]) for metric in COLUMNS):
        raise ValueError(f"{reference}: отсутствует обязательная метрика или её нормировка")
    result["by_window"] = {key: {"summary": result["summary"], "metrics": result["metrics"]}}
    score = float(scoreboard.overall_score([result], COLUMNS)["train85"])
    return {"score": score, "hosts": result["n_hosts"],
            "coverage": result["reference_info"]["evaluable_coverage"],
            "tasks": scoreboard.task_scores(result, COLUMNS, key),
            "metrics": {metric: float(result["metrics"][metric]) for metric in COLUMNS},
            "intervals": {metric: result["metrics_ci"][metric] for metric in COLUMNS
                          if metric in result["metrics_ci"]}}


def run_candidate(shards, refs: Path, folder: Path, recipe: dict) -> dict:
    from experiments.train85_history import initializer
    from methods.mdtgr.infer import export, load_checkpoint
    from methods.mdtgr.train import TrainConfig, train

    folder.mkdir(parents=True, exist_ok=True)
    name = recipe["name"]
    use_history = recipe.get("history", True)
    config = TrainConfig(**{key: value for key, value in recipe.items() if key not in {"name", "history"}},
                         episodes=EPISODES, anchors=512, random_weights=True)
    checkpoint = folder / "last.pt"
    if not (folder / "history.json").is_file():
        announce(f"Обучаю {name}" + (" после предобучения" if use_history else " с нуля"))
        progress: dict = {"phase": "training", "epochs": config.epochs, "history": []}

        def update(record: dict) -> None:
            progress["history"].append(record)
            save_json(folder / "progress.json", progress)

        init = initializer(folder.parent.parent, shards) if use_history else None
        train(shards, config, folder, holdout_start=day_window(DEV_DAYS[0])[0], initialize=init,
              on_epoch=update)
    if (folder / "progress.json").is_file():
        progress = read_json(folder / "progress.json")
        progress["phase"] = "scoring"
        save_json(folder / "progress.json", progress)
    model = load_checkpoint(checkpoint)
    windows = [*DEV[:-1], "test"]
    trials = {}
    for label, multipliers in WEIGHT_PROFILES.items():
        path = folder / f"dev-{label}.json"
        if path.is_file():
            trials[label] = read_json(path)
            continue
        weights = tuple(weight * multiplier for weight, multiplier in zip(config.weights, multipliers))
        exported = export(shards, model, folder / "vectors" / label, weights, windows=windows)
        report = {key: evaluate_window(exported["train"], exported[window], refs / window,
                                       refs / "validation", key)
                  for key, window in zip(DEV, windows)}
        score = sum(r["score"] for r in report.values()) / len(report)
        trials[label] = {"weights": weights, "score": score, "by_window": report}
        save_json(path, trials[label])
        announce(f"{name} · {label} · dev {score:.2f}")
    best = max(trials.values(), key=lambda trial: trial["score"])
    result = {"name": name, "checkpoint": str(checkpoint), "sha256": fingerprint(checkpoint),
              "architecture": config.architecture, "history": use_history, **best, "weight_trials": trials}
    save_json(folder / "result.json", result)
    return result


def finish(args, state: dict, shards, refs: Path) -> None:
    from methods.mdtgr.infer import export, load_checkpoint

    chosen = state["accepted"]
    checkpoint = Path(chosen["checkpoint"])
    if fingerprint(checkpoint) != chosen["sha256"]:
        raise ValueError("Контрольная сумма зафиксированного чекпойнта изменилась")
    model = load_checkpoint(checkpoint)
    folder = args.work / "holdout" / f"day{TEST_DAY:02d}"
    result_file = folder / "result.json"
    if result_file.exists():
        report = read_json(result_file)
    else:
        processed, _ = prepare_windows(args, folder, final=True)
        day_shards, day_refs = data_caches(processed, folder, ["train", "test"], ["test"])
        for field in ("cohort_sha256", "schema", "vocab"):
            if day_shards.manifest[field] != shards.manifest[field]:
                raise ValueError(f"День {TEST_DAY}: изменился train ({field})")
        if day_shards.manifest["shards"]["train"]["sha256"] != shards.manifest["shards"]["train"]["sha256"]:
            raise ValueError(f"День {TEST_DAY}: изменились потоки train")
        if day_shards.vocab != shards.vocab:
            raise ValueError(f"День {TEST_DAY}: изменились словари train")
        vectors = export(day_shards, model, folder / "vectors", tuple(chosen["weights"]), windows=["test"])
        report = evaluate_window(vectors["train"], vectors["test"], day_refs / "test",
                                 refs / "validation", f"test_day{TEST_DAY:02d}", n_boot=200)
        save_json(result_file, report)
    score = report["score"]
    final = {"accepted": chosen, "target": TARGET, "reached": score >= TARGET,
             "score": score, "test_day": TEST_DAY, "report": report}
    save_json(args.work / "final.json", final)
    state["phase"] = "complete"
    save_json(args.work / "status.json", state)
    announce(f"Финальный Score {score:.2f} / цель {TARGET:.0f} · {args.work / 'final.json'}")


def choose(args, has_next: bool, decision_path: Path) -> str:
    if not args.auto and sys.stdin.isatty():
        prompt = "1 — зафиксировать лучшую модель"
        if has_next:
            prompt += ", 0 — следующий кандидат"
        while True:
            try:
                decision = input(f"{prompt}: ").strip()
            except EOFError:
                break
            if decision == "1" or (decision == "0" and has_next):
                return decision
    announce("Жду решение: decide 1" + (" или decide 0" if has_next else ""))
    while True:
        if decision_path.exists():
            decision = read_json(decision_path)["value"]
            decision_path.unlink()
            if decision == "1" or (decision == "0" and has_next):
                return decision
        if args.auto and has_next:
            return "0"
        time.sleep(5)


def queue_decision(work: Path, decision: str) -> None:
    if decision not in {"0", "1"}:
        raise ValueError("Выберите 0 или 1")
    status = work / "status.json"
    state = read_json(status) if status.is_file() else {}
    if state.get("phase") != "decision":
        raise ValueError("Прогон пока не ждёт решения")
    if decision == "0" and len(state["results"]) >= len(RECIPES):
        raise ValueError("Все подготовленные кандидаты оценены")
    path = work / "decision.json"
    with (work / "decision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            raise ValueError("Решение уже отправлено")
        save_json(path, {"value": decision})


def run(args) -> None:
    import torch
    from experiments.train85_history import DAYS as HISTORY_DAYS, SAMPLE_STEP

    torch.set_num_threads(args.threads)
    state_path = args.work / "status.json"
    decision_path = args.work / "decision.json"
    protocol_path = args.work / "protocol.json"
    protocol = {"episodes": EPISODES, "dev": DEV, "test_day": TEST_DAY, "target": TARGET,
                "development": benchmark_config().to_dict(), "holdout": benchmark_config(final=True).to_dict(),
                "history_days": [2, *HISTORY_DAYS], "history_sample_step": SAMPLE_STEP,
                "weight_profiles": {name: list(profile) for name, profile in WEIGHT_PROFILES.items()},
                "recipes": [{**recipe, "weights": list(recipe["weights"])} for recipe in RECIPES]}
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError("Протокол прогона изменился. Выберите новый каталог --work.")
    else:
        save_json(protocol_path, protocol)
    state = read_json(state_path) if state_path.exists() else {"results": [], "target": TARGET}
    if state.get("phase") == "complete":
        announce(f"Прогон завершён · {args.work / 'final.json'}")
        return
    early = args.work / "development"
    if "phase" not in state:
        state["phase"] = "preparing"
        save_json(state_path, state)
    processed, names = prepare_windows(args, early)
    shards, refs = data_caches(processed, early, names, ["validation", *DEV[:-1], "test"])
    if not state.get("accepted"):
        while True:
            i = len(state["results"])
            if state.get("phase") != "decision" or not i:
                recipe = RECIPES[i]
                folder = args.work / "candidates" / recipe["name"]
                state.update(phase="training", candidate=recipe["name"])
                save_json(state_path, state)
                result_file = folder / "result.json"
                result = read_json(result_file) if result_file.exists() else run_candidate(shards, refs, folder, recipe)
                state["results"].append(result)
            state["best"] = max(state["results"], key=lambda item: item["score"])
            best = state["best"]
            latest = state["results"][-1]
            state["phase"] = "decision"
            save_json(state_path, state)
            announce(f"{latest['name']} · dev {latest['score']:.2f} · лучший {best['name']} {best['score']:.2f}")
            if choose(args, len(state["results"]) < len(RECIPES), decision_path) == "1":
                state.update(phase="holdout", accepted=best)
                save_json(state_path, state)
                break
            state["phase"] = "next"
            save_json(state_path, state)
    finish(args, state, shards, refs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk", type=Path, default=DEFAULT_DISK)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--raw-dir", type=Path, action="append", default=[])
    parser.add_argument("--wait-disk", action="store_true")
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--auto", action="store_true", help="train every candidate before waiting for acceptance")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("action", choices=["run", "status", "decide"], nargs="?", default="run")
    parser.add_argument("decision", choices=["0", "1"], nargs="?")
    args = parser.parse_args()
    args.work = (args.work or args.disk / "PT_PROJECT_ML" / "train85-day90").resolve()
    if args.action == "status":
        show_status(args.work)
        return 0
    if args.action == "decide":
        if args.decision is None:
            parser.error("decide требует 0 или 1")
        try:
            queue_decision(args.work, args.decision)
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    if args.decision is not None or args.threads < 1:
        parser.error("run не принимает решение, --threads должен быть положительным")
    if args.wait_disk:
        announce(f"Жду диск {args.disk}")
        while not args.disk.is_mount():
            time.sleep(10)
    elif args.work.is_relative_to(args.disk) and not args.disk.is_mount():
        parser.error(f"{args.disk} не смонтирован. Подключите диск или укажите --wait-disk")
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"прогон уже работает в {args.work}")
        from experiments.train85_history import pretrain

        pretrain(args.work, args.disk / "PT_PROJECT_ML", args.threads)
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
