"""Dataset metadata and inference job records, scoped to the authenticated owner."""

from datetime import datetime, timezone
import hashlib
import json
from uuid import uuid4

from fastapi import Request
from sqlalchemy import JSON, Column, ForeignKey, String, Table, insert, select, update

from .database import metadata, workspaces

jobs = Table(
    "jobs", metadata,
    Column("id", String(36), primary_key=True),
    Column("owner_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("status", String(16), nullable=False),
    Column("created", String(40), nullable=False),
    Column("finished", String(40)),
    Column("result", JSON(none_as_null=True)),
    Column("result_sha256", String(64)),
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def start_job(engine, owner):
    job = str(uuid4())
    with engine.begin() as db:
        db.execute(insert(jobs).values(id=job, owner_id=owner, created=timestamp(), status="running"))
    return job


def finish_job(engine, job, status, result=None):
    digest = None
    if status == "succeeded" and result is not None:
        validate_embedding(result)
        digest = result_digest(result)
    with engine.begin() as db:
        db.execute(update(jobs).where(jobs.c.id == job).values(
            status=status, finished=timestamp(), result=result, result_sha256=digest))


def result_digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_embedding(result):
    from deploy.inference.adapter import validate_response
    if not isinstance(result, dict) or not isinstance(result.get("provenance"), dict):
        raise ValueError("Invalid stored embedding")
    digest = result["provenance"].get("input_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Invalid stored embedding input hash")
    validate_response(result, digest)


def embedding_result(engine, owner, job):
    if not isinstance(job, str) or len(job) != 36:
        return None
    with engine.connect() as db:
        row = db.execute(select(jobs.c.result, jobs.c.result_sha256).where(
            jobs.c.id == job, jobs.c.owner_id == owner, jobs.c.status == "succeeded"
        )).one_or_none()
    if row is None:
        return None
    try:
        validate_embedding(row.result)
        if row.result_sha256 != result_digest(row.result):
            return None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
    return row.result


def add_routes(app, engine, user, error):
    @app.get("/api/datasets")
    def datasets(request: Request):
        owner = user(request)
        if not owner:
            return error(401, "Войдите, чтобы открыть данные.")
        with engine.connect() as db:
            return [dict(row) for row in db.execute(
                select(workspaces.c.id, workspaces.c.name, workspaces.c.updated)
                .where(workspaces.c.owner_id == owner)
                .order_by(workspaces.c.updated.desc())
                .limit(100)
            ).mappings()]

    @app.get("/api/jobs/{key}")
    def read_job(key: str, request: Request):
        owner = user(request)
        if not owner:
            return error(401, "Войдите, чтобы открыть запуск.")
        if len(key) != 36:
            return error(404, "Запуск не найден.")
        with engine.connect() as db:
            row = db.execute(
                select(jobs.c.id, jobs.c.status, jobs.c.created, jobs.c.finished)
                .where(jobs.c.id == key, jobs.c.owner_id == owner)
            ).mappings().one_or_none()
        return dict(row) if row is not None else error(404, "Запуск не найден.")
