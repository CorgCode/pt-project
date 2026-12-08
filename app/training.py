"""Local live dashboard for the LANL training experiment."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from experiments.train85 import (DEFAULT_DISK, DEV_DAYS, FIT_DAYS, RECIPES, SOURCE_DAY, TARGET,
                                 TEST_DAY, queue_decision, read_json)
from experiments.train85_local import describe_recipes
from experiments.train85_ready import RECIPES as READY_RECIPES

ASSETS = Path(__file__).with_name("training_static")


def optional_json(path: Path) -> dict:
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def log_tail(path: Path) -> list[str]:
    try:
        with path.open("rb") as stream:
            stream.seek(max(path.stat().st_size - 8192, 0))
            return stream.read().decode("utf-8", errors="replace").splitlines()[-30:]
    except FileNotFoundError:
        return []


def status(work: Path, log: Path) -> dict:
    state = optional_json(work / "status.json")
    historical = optional_json(work / "history" / "progress.json")
    current = state.get("candidate")
    days = []
    downloads_paused = (work / "downloads-paused").is_file()
    if downloads_paused and state.get("phase") == "preparing":
        state = {**state, "phase": "paused-downloads"}
    for day in (SOURCE_DAY, *FIT_DAYS, *DEV_DAYS):
        archive = work / "raw" / f"netflow_day-{day:02d}.bz2"
        try:
            size = archive.stat().st_size
            phase = "ready"
        except FileNotFoundError:
            try:
                size = archive.with_suffix(".bz2.part").stat().st_size
                phase = "paused" if downloads_paused else "downloading"
            except FileNotFoundError:
                size, phase = 0, "pending"
        days.append({"day": day, "phase": phase, "bytes": size})
    active = optional_json(work / "candidates" / current / "progress.json") if current else {}
    local = optional_json(work / "local" / "status.json")
    if local.get("candidate"):
        local["progress"] = optional_json(work / "local" / local["candidate"] / "progress.json")
        local["recipes"] = describe_recipes()
        if local["phase"] == "complete" and len(local["results"]) < len(local["recipes"]):
            local["phase"] = "between"
    tuning = optional_json(work / "local" / "tuning" / "status.json")
    if tuning and local:
        local["recipes"] += tuning["recipes"]
        local["results"] += tuning["results"]
        local["best"] = max(local["results"], key=lambda result: result["score"])
        local["screened"] = {f"tune-{key}": value for key, value in tuning["screened"].items()}
        if tuning["phase"] != "complete":
            local["phase"] = f"tuning-{tuning['phase']}"
            local["candidate"] = tuning.get("candidate")
            local["error"] = tuning.get("error")
        if tuning.get("candidate") == "tune-donor":
            local["progress"] = optional_json(work / "local" / "tuning" / "fine-tune" / "progress.json")
    sweep_root = work / "local" / "sweep"
    sweep = optional_json(sweep_root / "status.json")
    if sweep and local:
        local["sweep"] = {"phase": sweep["phase"], "target": sweep["target"],
                          "total": len(sweep["recipes"]), "evaluated": len(sweep["results"]),
                          "failed": len(sweep.get("failures", {})), "day": sweep.get("day")}
        local["recipes"] += sweep["recipes"]
        local["results"] += sweep["results"]
        local["best"] = max(local["results"], key=lambda result: result["score"])
        if sweep["phase"] not in {"queued", "complete", "target"}:
            local["phase"] = f"sweep-{sweep['phase']}"
            local["candidate"] = sweep.get("candidate")
            local["error"] = sweep.get("error")
            if sweep["phase"] == "training":
                local["progress"] = optional_json(sweep_root / "focused-training" / "progress.json")
    neural_root = work / "local" / "neural"
    neural = optional_json(neural_root / "status.json")
    if neural and local:
        local["recipes"] += neural["recipes"]
        local["results"] += neural["results"]
        local["best"] = max(local["results"], key=lambda result: result["score"])
        if neural["phase"] not in {"complete", "target"}:
            local["phase"] = f"neural-{neural['phase']}"
            local["candidate"] = neural.get("candidate")
            local["error"] = neural.get("error")
        if neural.get("candidate"):
            local["progress"] = optional_json(neural_root / neural["candidate"] / "progress.json")
    forecast = optional_json(work / "local" / "forecast" / "status.json")
    if forecast and local:
        local["recipes"] += forecast["recipes"]
        local["results"] += forecast["results"]
        local["best"] = max(local["results"], key=lambda result: result["score"])
        local["direct_forecast"] = forecast.get("direct", {})
        if forecast["phase"] != "complete":
            local["phase"] = f"forecast-{forecast['phase']}"
            local["candidate"] = forecast.get("candidate")
            local["error"] = forecast.get("error")
    merge_root = work / "local" / "merge"
    merge = optional_json(merge_root / "status.json")
    if merge and local:
        local["recipes"] += merge["recipes"]
        local["results"] += merge["results"]
        local["best"] = max(local["results"], key=lambda result: result["score"])
        if merge["phase"] not in {"complete", "target"}:
            local["phase"] = f"merge-{merge['phase']}"
            local["candidate"] = merge.get("candidate")
            local["error"] = merge.get("error")
        if merge.get("candidate"):
            local["progress"] = optional_json(merge_root / merge["candidate"] / "progress.json")
    if local:
        local["hybrid"] = optional_json(work / "local" / "hybrid.json")
    ready_root = work / "ready"
    ready = optional_json(ready_root / "status.json")
    if ready.get("candidate"):
        key = next((key for key, label, *_ in READY_RECIPES if label == ready["candidate"]), None)
        if key:
            ready["progress"] = optional_json(ready_root / f"through-{ready['dev']}" / key / "progress.json")
    return {"target": TARGET, "test_day": TEST_DAY, "source_day": SOURCE_DAY,
            "fit_days": FIT_DAYS, "dev_days": DEV_DAYS, "downloads": days,
            "downloads_paused": downloads_paused,
            "state": state, "historical": historical, "active": active,
            "recipes": [{"name": row["name"], "epochs": row["epochs"],
                         "architecture": row["architecture"], "history": row.get("history", True)}
                        for row in RECIPES],
            "logs": log_tail(log), "final": optional_json(work / "final.json"), "local": local, "ready": ready,
            "decision_pending": (work / "decision.json").is_file()}


def serve(work: Path, log: Path, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code: int, payload: dict) -> None:
            self.reply(code, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path == "/api/status":
                try:
                    self.send_json(200, status(work, log))
                except (OSError, ValueError):
                    self.send_json(503, {"error": "Данные прогона временно недоступны"})
                return
            files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                     "/app.css": ("app.css", "text/css")}
            asset = files.get(self.path)
            if asset is None:
                self.send_error(404)
                return
            filename, kind = asset
            self.reply(200, (ASSETS / filename).read_bytes(), f"{kind}; charset=utf-8")

        def do_POST(self) -> None:
            if self.path != "/api/decision":
                self.send_error(404)
                return
            origin = self.headers.get("Origin")
            allowed = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if origin not in allowed or self.headers.get_content_type() != "application/json":
                self.send_json(403, {"error": "Откройте локальный дашборд для отправки решения"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256:
                    raise ValueError("Некорректное решение")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Некорректное решение")
                queue_decision(work, data.get("value"))
            except (OSError, ValueError) as exc:
                self.send_json(409, {"error": str(exc)})
            else:
                self.send_json(202, {"status": "accepted"})

        def log_message(self, format: str, *args) -> None:
            if self.path != "/api/status":
                super().log_message(format, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_DISK / "PT_PROJECT_ML" / "train85-day90")
    parser.add_argument("--log", type=Path, default=Path.home() / "Library/Logs/pt-train85-day90.log")
    parser.add_argument("--port", type=int, default=8942)
    args = parser.parse_args()
    with serve(args.work, args.log, args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
