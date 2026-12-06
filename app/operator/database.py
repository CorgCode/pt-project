"""SQLAlchemy persistence for the hosted operator application."""

import hmac
import re
import secrets
import time
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON, BigInteger, Column, ForeignKey, LargeBinary, MetaData, String, Table,
    and_, create_engine, delete, func, insert, select, update,
)
from sqlalchemy.exc import IntegrityError

from .accounts import Accounts, SESSION_TTL, password_hash
from .server import WorkspaceConflict, expected_revision, validate, workspace_snapshot

metadata = MetaData()
users = Table(
    "users", metadata,
    Column("id", String(32), primary_key=True),
    Column("name", String(64), nullable=False, unique=True),
    Column("salt", LargeBinary, nullable=False),
    Column("verifier", LargeBinary, nullable=False),
    Column("role", String(16), nullable=False, server_default="analyst"),
)
sessions = Table(
    "sessions", metadata,
    Column("token", LargeBinary, primary_key=True),
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("expires", BigInteger, nullable=False, index=True),
)
workspaces = Table(
    "workspaces", metadata,
    Column("owner_id", ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("id", String(36), primary_key=True),
    Column("name", String(120), nullable=False),
    Column("payload", JSON, nullable=False),
    Column("updated", String(40), nullable=False),
)


def connect_database(url):
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)


class DatabaseAccounts:
    def __init__(self, engine):
        self.engine = engine

    def add(self, name, password):
        name = name.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", name):
            raise ValueError("Имя: 3–64 латинских символа, цифры, точка, дефис или подчёркивание.")
        if not 8 <= len(password) <= 256:
            raise ValueError("Пароль должен содержать от 8 до 256 символов.")
        salt = secrets.token_bytes(16)
        verifier = password_hash(password, salt)
        try:
            with self.engine.begin() as db:
                db.execute(insert(users).values(id=secrets.token_hex(16), name=name,
                                                salt=salt, verifier=verifier))
        except IntegrityError as error:
            raise ValueError("Такое имя уже занято.") from error

    def login(self, name, password):
        if len(password) > 256 or len(name) > 256:
            return None
        with self.engine.connect() as db:
            row = db.execute(select(users.c.id, users.c.salt, users.c.verifier).where(
                users.c.name == name.strip().lower())).one_or_none()
        verifier = password_hash(password, row.salt if row else bytes(16))
        if not row or not hmac.compare_digest(verifier, row.verifier):
            return None
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with self.engine.begin() as db:
            db.execute(delete(sessions).where(sessions.c.expires <= now))
            db.execute(insert(sessions).values(token=Accounts.digest(token), user_id=row.id,
                                               expires=now + SESSION_TTL))
        return token

    def identify(self, token):
        if not token or len(token) != 43:
            return None
        with self.engine.connect() as db:
            return db.execute(select(sessions.c.user_id).join(users).where(
                sessions.c.token == Accounts.digest(token),
                sessions.c.expires > int(time.time()),
                users.c.role.in_(("analyst", "admin")),
            )).scalar_one_or_none()

    def logout(self, token):
        if token and len(token) == 43:
            with self.engine.begin() as db:
                db.execute(delete(sessions).where(sessions.c.token == Accounts.digest(token)))


class DatabaseWorkspaces:
    def __init__(self, engine, owner):
        self.engine = engine
        self.owner = owner

    def owned(self, key):
        return and_(workspaces.c.owner_id == self.owner, workspaces.c.id == key)

    def list(self):
        with self.engine.connect() as db:
            return [dict(row) for row in db.execute(
                select(workspaces.c.id, workspaces.c.name, workspaces.c.updated)
                .where(workspaces.c.owner_id == self.owner)
                .order_by(workspaces.c.updated.desc())
            ).mappings()]

    def get(self, key):
        if len(key) > 36:
            return None
        with self.engine.connect() as db:
            saved = db.execute(select(workspaces.c.payload).where(self.owned(key))).scalar_one_or_none()
        return workspace_snapshot(saved) if saved is not None else None

    def save(self, payload, key=None):
        saved = self.save_versioned(payload, key)
        return saved["id"] if saved else None

    def save_versioned(self, payload, key=None):
        expected = expected_revision(payload) if isinstance(payload, dict) else None
        inference_id = payload.get("inferenceId") if isinstance(payload, dict) else None
        payload = validate(payload)
        payload["revision"] = str(uuid.uuid4())
        if inference_id is not None:
            from deploy.inference.adapter import csv_digest
            from .resources import embedding_result

            result = embedding_result(self.engine, self.owner, inference_id)
            if not result or result["provenance"]["input_sha256"] != csv_digest(payload["csv"]):
                raise ValueError("Результат модели недоступен для этого CSV.")
            payload["inferenceId"] = inference_id
        values = dict(name=payload["name"], payload=payload,
                      updated=datetime.now(timezone.utc).isoformat())
        with self.engine.begin() as db:
            if key is None:
                key = str(uuid.uuid4())
                db.execute(insert(workspaces).values(owner_id=self.owner, id=key, **values))
            else:
                statement = update(workspaces).where(self.owned(key))
                if expected is not None:
                    statement = statement.where(func.coalesce(workspaces.c.payload["revision"].as_string(),
                                                              "legacy") == expected)
                if not db.execute(statement.values(**values)).rowcount:
                    if expected is not None and db.execute(
                        select(workspaces.c.id).where(self.owned(key))
                    ).scalar_one_or_none():
                        raise WorkspaceConflict("Набор обновлён в другом окне или другой сессии.")
                    return None
        return {"id": key, "revision": payload["revision"]}


def check_database(engine):
    from .resources import jobs

    with engine.connect() as db:
        db.execute(select(users.c.id).limit(0))
        db.execute(select(sessions.c.token).limit(0))
        db.execute(select(workspaces.c.id).limit(0))
        db.execute(select(jobs.c.result, jobs.c.result_sha256).limit(0))
