"""Owner-scoped gateway for asynchronous model explanations."""
import hashlib
import json
import math
import re
from time import time
import urllib.error
import urllib.request
from uuid import uuid4

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from deploy.inference.adapter import ADAPTER_API, MAX_EMBEDDING_RESPONSE, csv_digest, input_csv, validate_response
from hostquery.schema import SCHEMA, envelope


def validate_explanation(result, ticket):
    if not isinstance(result, dict):
        raise ValueError("Expected an explanation object")
    if (result.get("schema") != "pair-shap/1" or result.get("input_sha256") != ticket["digest"]
            or result.get("a") != ticket["a"] or result.get("b") != ticket["b"]
            or result.get("method") != "exact_group_shap"):
        raise ValueError("Wrong model explanation")
    if ticket.get("grouping") and result.get("grouping", "protocol") != ticket["grouping"]:
        raise ValueError("Wrong explanation grouping")
    data = {key: value for key, value in result.items() if key != "sha256"}
    actual = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if result.get("sha256") != actual:
        raise ValueError("Explanation checksum mismatch")
    for key in ("pair_cosine", "nearest_margin", *(["pair_distance"] if "pair_distance" in result["outputs"] else [])):
        output = result["outputs"][key]
        contributions = output["contributions"]
        values = [output["base_value"], output["value"], *[row["value"] for row in contributions]]
        if (len(contributions) != 8 or [row["key"] for row in contributions] != list(range(8))
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                or abs(values[0] + sum(values[2:]) - values[1]) > 1e-8):
            raise ValueError("Invalid SHAP additivity or feature alignment")
    if "pair_distance" in result["outputs"]:
        distance, cosine = result["outputs"]["pair_distance"], result["outputs"]["pair_cosine"]
        if (abs(distance["value"] - (1 - cosine["value"])) > 1e-8
                or abs(distance["base_value"] - (1 - cosine["base_value"])) > 1e-8
                or any(abs(a["value"] + b["value"]) > 1e-8
                       for a, b in zip(distance["contributions"], cosine["contributions"], strict=True))):
            raise ValueError("Distance SHAP differs from cosine SHAP")
    model = result["model"]
    if model.get("method") != "multiday_codebook" or model.get("dimensions") != 896:
        raise ValueError("Expected the frozen multiday_codebook")
    items = result["embeddings"]
    provenance = {**model, "schema": SCHEMA, "adapter_api": ADAPTER_API, "source": "csv", "synthetic": False,
                  "input_sha256": ticket["digest"], "hosts": len(items),
                  "artifact_manifest_sha256": result.get("artifact_manifest_sha256")}
    validate_response(envelope("dataset", provenance=provenance, dataset=items, kind="vectors",
                      stats={"hosts": len(items), "dimensions": model["dimensions"]},
                      query={"method": model["method"]}), ticket["digest"])
    vectors = {row["id"]: row for row in items}
    if (len(result["population"]) != len(vectors) or set(result["population"]) != set(vectors)
            or result["reference"] in {ticket["a"], ticket["b"]}
            or not {ticket["a"], ticket["b"], result["runner"], result["reference"]} <= set(vectors)):
        raise ValueError("Explanation population differs from embeddings")
    background = result.get("background_hosts")
    if background is not None and (not isinstance(background, list) or not 1 <= len(background) <= 5
            or len(set(background)) != len(background) or len(background) != result["background_size"]
            or result["reference"] != background[0] or not set(background) <= set(vectors)
            or set(background) & {ticket["a"], ticket["b"]}):
        raise ValueError("Invalid explanation background sample")
    a = vectors[ticket["a"]]
    scores = {host: sum(x * y for x, y in zip(a["v"], row["v"])) / (a["norm"] * row["norm"])
              for host, row in vectors.items() if host != ticket["a"]}
    score = scores[ticket["b"]]
    ranking = result["ranking"]
    if (len(ranking) != len(scores) or {row["id"] for row in ranking} != set(scores)
            or any(not math.isfinite(row["cosine"]) or abs(row["cosine"] - scores[row["id"]]) > 1e-8 for row in ranking)
            or any(left["cosine"] < right["cosine"] - 1e-8 for left, right in zip(ranking, ranking[1:]))):
        raise ValueError("Ranking does not match model vectors")
    alternatives = {host: value for host, value in scores.items() if host != ticket["b"]}
    if (result["runner"] not in alternatives or not alternatives
            or abs(scores[result["runner"]] - max(alternatives.values())) > 1e-8
            or abs(result["outputs"]["pair_cosine"]["value"] - score) > 1e-8
            or abs(result["outputs"]["nearest_margin"]["value"] - (score - scores[result["runner"]])) > 1e-8):
        raise ValueError("SHAP does not explain the returned model vectors or nearest competitor")
    lower = 1 + sum(value > score + 1e-8 for value in scores.values())
    upper = sum(value >= score - 1e-8 for value in scores.values())
    if not lower <= result["rank"] <= upper:
        raise ValueError("Incorrect neighbor rank")
    return result


def add_routes(app, inference_url, user, error, engine=None):
    tickets = {}
    upstream = inference_url.rsplit("/", 1)[0] + "/explanations"

    def load_ticket(key, owner):
        if engine is None:
            return tickets.get(key)
        from sqlalchemy import select
        from .resources import jobs
        with engine.connect() as db:
            value = db.execute(select(jobs.c.result).where(jobs.c.id == key, jobs.c.owner_id == owner)).scalar_one_or_none()
        return value if isinstance(value, dict) and value.get("_kind") == "pair-explanation-job/1" else None

    def save_ticket(key, ticket, response=None):
        if response is not None:
            ticket = {**ticket, "_response": response}
        if engine is None:
            if response is None:
                tickets[key] = ticket
            return
        from sqlalchemy import update
        from .resources import jobs, timestamp
        values = {"result": ticket}
        if response is not None:
            values.update(status="succeeded" if response["status"] == "complete" else "failed", finished=timestamp())
        with engine.begin() as db:
            db.execute(update(jobs).where(jobs.c.id == key, jobs.c.owner_id == ticket["owner"]).values(**values))

    def ticket_count():
        if engine is None:
            for key in list(tickets):
                if time() - tickets[key]["created"] > 3600:
                    del tickets[key]
            return len(tickets)
        from datetime import datetime, timedelta, timezone
        from sqlalchemy import func, select
        from .resources import jobs
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with engine.connect() as db:
            return db.execute(select(func.count()).select_from(jobs).where(
                jobs.c.result["_kind"].as_string() == "pair-explanation-job/1",
                jobs.c.created >= cutoff,
            )).scalar_one()

    def call(url, payload=None):
        request = urllib.request.Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read(MAX_EMBEDDING_RESPONSE + 1)
        if len(body) > MAX_EMBEDDING_RESPONSE:
            raise ValueError("Explanation response exceeds the limit")
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError("Expected an explanation response object")
        return result

    @app.post("/api/explanations")
    async def create(request: Request):
        owner = await run_in_threadpool(user, request)
        if not owner:
            return error(401, "Войдите, чтобы запросить объяснение у модели.")
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return error(415, "Ожидается JSON.")
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 4 * 1024 * 1024:
                return error(413, "CSV слишком большой.")
        try:
            data = json.loads(body)
            csv = input_csv(data)
            first, second = data["a"], data["b"]
            grouping = data.get("grouping", "protocol")
            if grouping not in ("service", "protocol"):
                raise ValueError("Invalid grouping")
            if not all(isinstance(host, str) and 0 < len(host) <= 500 for host in (first, second)) or first == second:
                raise ValueError("Invalid pair")
        except (ValueError, KeyError, TypeError, RecursionError):
            return error(422, "Нужны исходный CSV и два разных устройства.")
        if await run_in_threadpool(ticket_count) >= 128:
            return error(429, "Слишком много расчётов. Повторите позже.")
        try:
            result = await run_in_threadpool(call, upstream, {"csv": csv, "a": first, "b": second, "grouping": grouping})
            if not isinstance(result.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,100}", result["id"]):
                raise ValueError("Invalid explanation ticket")
        except urllib.error.HTTPError as exc:
            if exc.code in (422, 501):
                return error(422, "Для объяснения нужны поддерживаемая модель и полные записи NetFlow обучающей когорты.")
            return error(503, "Модель занята. Повторите запрос позже.")
        except (ValueError, TypeError, KeyError):
            return error(502, "Сервис объяснений вернул некорректный ответ.")
        except OSError:
            return error(503, "Сервис объяснений недоступен.")
        if engine is not None:
            from .resources import start_job
            key = await run_in_threadpool(start_job, engine, owner)
        else:
            key = str(uuid4())
        ticket = {"_kind": "pair-explanation-job/1", "owner": owner, "upstream": result["id"], "created": time(),
                        "digest": csv_digest(csv), "a": first, "b": second, "grouping": grouping}
        await run_in_threadpool(save_ticket, key, ticket)
        return JSONResponse({"id": key, "status": result.get("status", "running")}, status_code=202)

    @app.get("/api/explanations/{key}")
    async def read(key: str, request: Request):
        owner = await run_in_threadpool(user, request)
        if not owner:
            return error(401, "Войдите, чтобы открыть объяснение.")
        if len(key) != 36:
            return error(404, "Расчёт не найден или срок хранения истёк.")
        ticket = await run_in_threadpool(load_ticket, key, owner)
        if (not ticket or ticket.get("owner") != owner
                or not isinstance(ticket.get("created"), (int, float)) or time() - ticket["created"] > 3600):
            return error(404, "Расчёт не найден или срок хранения истёк.")
        try:
            result = ticket.get("_response") or await run_in_threadpool(call, upstream + "/" + ticket["upstream"])
            if result.get("status") == "complete":
                validate_explanation(result["result"], ticket)
            elif result.get("status") not in {"running", "failed"}:
                raise ValueError("Invalid explanation state")
            if result["status"] in {"complete", "failed"} and "_response" not in ticket:
                await run_in_threadpool(save_ticket, key, ticket, result)
            return result
        except (OSError, ValueError, KeyError, TypeError):
            return error(502, "Не удалось проверить результат объяснения.")
