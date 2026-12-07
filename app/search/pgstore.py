"""Хранилище эмбеддингов в PostgreSQL + pgvector и поиск соседей средствами базы.

Каждое пространство и окно лежит в своей таблице ``search_emb_<id>`` (host_id, вектор фиксированной размерности),
реестр таблиц — ``search_spaces``. Размерность фиксирована, поэтому на таблицу можно навесить индекс HNSW.

Режимы поиска:
  приближённый (по умолчанию) — индекс HNSW (его строит ``load`` или команда ``index``): быстрее на больших таблицах,
                                но может пропустить часть настоящих соседей. Если индекса под нужную близость нет,
                                поиск идёт точным перебором, а причина сообщается в ``fallback_note``;
  точный (exact) — перебор всей таблицы.
Расстояния pgvector: ``<=>`` — косинусное (косинус = 1 − расстояние), ``<->`` — евклидово.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from app.search.common import BASE_COLUMNS, DEFAULT_K, METRICS, _check_ids, _matrix, score_column

DEFAULT_DSN = "postgresql://search:search@127.0.0.1:5433/search"       # см. docker-compose.yml
MAX_HNSW_DIM = 2000                                                    # ограничение pgvector для HNSW-индекса
MAX_EF_SEARCH = 1000                                                   # предел hnsw.ef_search в pgvector
OPERATOR = {"cosine": "<=>", "euclidean": "<->"}
OPCLASS = {"cosine": "vector_cosine_ops", "euclidean": "vector_l2_ops"}

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS search_spaces (
    id serial PRIMARY KEY,
    space text NOT NULL,
    win text NOT NULL,
    dim int NOT NULL,
    n_hosts int NOT NULL,
    shared_coordinates boolean NOT NULL DEFAULT false,
    source text,
    index_metric text,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (space, win)
)
"""


def connect(dsn: str | None = None):
    import psycopg
    dsn = dsn or os.environ.get("PT_SEARCH_DSN") or DEFAULT_DSN
    try:
        conn = psycopg.connect(dsn, autocommit=True)        # блоки conn.transaction() ниже — настоящие BEGIN/COMMIT
    except psycopg.OperationalError as exc:
        raise SystemExit(f"не удалось подключиться к базе ({exc}).\nЗапустите её: "
                         "docker compose -f app/search/docker-compose.yml up -d\n"
                         "или укажите --dsn / переменную PT_SEARCH_DSN") from None
    with conn.transaction():
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
    return conn


def _table(table_id: int) -> str:
    return f"search_emb_{int(table_id)}"            # имя строится из числа, внешних строк в SQL нет


def _vec_text(row) -> str:
    return "[" + ",".join(f"{v:.9g}" for v in row) + "]"


def _parse(text: str) -> np.ndarray:
    return np.array(text.strip("[]").split(","), dtype=float)


def list_spaces(conn) -> pd.DataFrame:
    rows = conn.execute("SELECT space, win, dim, n_hosts, shared_coordinates, index_metric, loaded_at, source "
                        "FROM search_spaces ORDER BY space, win").fetchall()
    return pd.DataFrame(rows, columns=["space", "window", "dim", "hosts", "shared_coordinates",
                                       "hnsw_index", "loaded_at", "source"])


def load_space(conn, space: str, window: str, frame: pd.DataFrame, shared: bool = False, source: str | None = None) -> int:
    """Записать векторы окна в базу; прежняя таблица этого пространства и окна заменяется целиком (в одной транзакции)."""
    x = _matrix(frame, "загрузка")
    ids = [str(h) for h in frame.index]
    _check_ids(pd.Index(ids), "загрузка")
    norms = np.linalg.norm(x, axis=1)
    with conn.transaction():
        old = conn.execute("SELECT id FROM search_spaces WHERE space = %s AND win = %s FOR UPDATE", (space, window)).fetchone()
        if old:
            conn.execute(f"DROP TABLE IF EXISTS {_table(old[0])}")
            conn.execute("DELETE FROM search_spaces WHERE id = %s", (old[0],))
        tid = conn.execute("INSERT INTO search_spaces (space, win, dim, n_hosts, shared_coordinates, source) "
                           "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                           (space, window, x.shape[1], len(ids), bool(shared), source)).fetchone()[0]
        t = _table(tid)
        conn.execute(f"CREATE TABLE {t} (pos int PRIMARY KEY, host_id text NOT NULL UNIQUE, "
                     f"norm double precision NOT NULL, vector vector({int(x.shape[1])}) NOT NULL)")
        with conn.cursor() as cur, cur.copy(f"COPY {t} (pos, host_id, norm, vector) FROM STDIN") as cp:
            for i, (h, row, n) in enumerate(zip(ids, x, norms)):
                cp.write_row((i, h, float(n), _vec_text(row)))
    return len(ids)


def _entry(conn, space: str, window: str):
    row = conn.execute("SELECT id, dim, n_hosts, shared_coordinates, index_metric FROM search_spaces "
                       "WHERE space = %s AND win = %s", (space, window)).fetchone()
    if not row:
        raise SystemExit(f"в базе нет пространства {space!r}, окно {window!r}. Загрузите его: "
                         f"python -m app.search load --space {space} --window {window}")
    return row


def create_index(conn, space: str, window: str, metric: str = "cosine", m: int = 16, ef_construction: int = 64) -> str:
    """Индекс HNSW под выбранную близость; приближённый поиск с этой близостью требует именно его."""
    if metric not in METRICS:
        raise ValueError(f"metric должен быть одним из {METRICS}")
    tid, dim, *_ = _entry(conn, space, window)
    if dim > MAX_HNSW_DIM:
        raise ValueError(f"HNSW в pgvector поддерживает до {MAX_HNSW_DIM} измерений, а здесь {dim}")
    t, name = _table(tid), f"{_table(tid)}_hnsw"
    with conn.transaction():
        conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(f"CREATE INDEX {name} ON {t} USING hnsw (vector {OPCLASS[metric]}) "
                     f"WITH (m = {int(m)}, ef_construction = {int(ef_construction)})")
        conn.execute("UPDATE search_spaces SET index_metric = %s WHERE id = %s", (metric, tid))
    return name


def drop_index(conn, space: str, window: str) -> None:
    tid, *_ = _entry(conn, space, window)
    with conn.transaction():
        conn.execute(f"DROP INDEX IF EXISTS {_table(tid)}_hnsw")
        conn.execute("UPDATE search_spaces SET index_metric = NULL WHERE id = %s", (tid,))


def drop_space(conn, space: str, window: str | None = None) -> list[str]:
    """Удалить пространство из базы (все окна или одно) вместе с индексами; вернуть удалённые окна."""
    query = "SELECT id, win FROM search_spaces WHERE space = %s" + (" AND win = %s" if window else "") + " ORDER BY win"
    rows = conn.execute(query, (space, window) if window else (space,)).fetchall()
    if not rows:
        raise SystemExit(f"в базе нет пространства {space!r}" + (f", окно {window!r}" if window else "") + ". Список: python -m app.search spaces")
    with conn.transaction():
        for tid, _ in rows:
            conn.execute(f"DROP TABLE IF EXISTS {_table(tid)}")
            conn.execute("DELETE FROM search_spaces WHERE id = %s", (tid,))
    return [w for _, w in rows]


def fetch_vectors(conn, space: str, window: str, hosts) -> pd.DataFrame:
    """Векторы хостов из другого окна того же пространства (для запроса по --query-window)."""
    tid, *_ = _entry(conn, space, window)
    hosts = [str(h) for h in hosts]
    rows = dict(conn.execute(f"SELECT host_id, vector::text FROM {_table(tid)} WHERE host_id = ANY(%s::text[])", (hosts,)).fetchall())
    lost = [h for h in hosts if h not in rows]
    if lost:
        raise KeyError(f"в окне {window} нет хостов: {', '.join(lost[:5])}" + (" ..." if len(lost) > 5 else ""))
    return pd.DataFrame([_parse(rows[h]) for h in hosts], index=pd.Index(hosts, name="host_id"))


class PgIndex:
    """Запросы к одной таблице пространства: поиск соседей выполняет PostgreSQL."""

    def __init__(self, conn, space: str, window: str = "train", metric: str = "cosine",
                 approx: bool | None = None, ef_search: int = 100):
        """approx: None — по индексу HNSW, если он есть под эту близость, иначе точный перебор (причина в fallback_note);
        True — только по индексу (нет индекса — ошибка); False — всегда точный перебор."""
        if metric not in METRICS:
            raise ValueError(f"metric должен быть одним из {METRICS}")
        tid, self.dim, self._n, self.shared, self.index_metric = _entry(conn, space, window)
        self.fallback_note = None
        if approx is not False and self.index_metric != metric:
            have = f"сейчас индекс под {self.index_metric}" if self.index_metric else "индекса нет"
            hint = f"python -m app.search index --space {space} --window {window} --metric {metric}"
            if approx:
                raise ValueError(f"для приближённого поиска ({metric}) нужен индекс HNSW: {have}. Создайте: {hint}")
            approx = False
            self.fallback_note = f"индекса HNSW под {metric} нет ({have}), поиск точным перебором. Индекс: {hint}"
        elif approx is None:
            approx = True
        self.conn, self.space, self.window, self.metric = conn, space, window, metric
        self.approx, self.ef_search = bool(approx), int(ef_search)
        self._t = _table(tid)

    def __len__(self) -> int:
        return self._n

    def __contains__(self, host_id) -> bool:
        return self.conn.execute(f"SELECT 1 FROM {self._t} WHERE host_id = %s", (str(host_id),)).fetchone() is not None

    @property
    def mode(self) -> str:
        return f"HNSW, ef_search={self.ef_search}" if self.approx else "точный"

    # ---- запросы -------------------------------------------------------------------------------------
    def query_host(self, host_id, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        return self.query_hosts([host_id], k, threshold)

    def query_hosts(self, host_ids, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи хостов из таблицы; сам хост в выдачу не попадает."""
        ids = [str(h) for h in host_ids]
        found = {h: (v, n) for h, v, n in self.conn.execute(
            f"SELECT host_id, vector::text, norm FROM {self._t} WHERE host_id = ANY(%s::text[])", (ids,)).fetchall()}
        missing = [h for h in ids if h not in found]
        if missing:
            raise KeyError(f"хостов нет в индексе: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else ""))
        if self.metric == "cosine":
            zero = [h for h in ids if found[h][1] == 0]
            if zero:
                raise ValueError(f"нулевой вектор у хоста {zero[0]}: косинус не определён")
        return self._run([(h, found[h][0]) for h in ids], "existing", k, threshold, exclude_self=True)

    def query_vector(self, vector, k: int = DEFAULT_K, threshold: float | None = None, query_id: str = "new") -> pd.DataFrame:
        return self.query_vectors(pd.DataFrame([np.asarray(vector, dtype=float)], index=[query_id]), k, threshold)

    def query_vectors(self, vectors: pd.DataFrame, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи для векторов извне таблицы (новые хосты, другое окно). Сам вектор из таблицы не исключается."""
        q = _matrix(vectors, "запрос")
        ids = pd.Index(vectors.index.astype(str))
        _check_ids(ids, "запрос")
        if q.shape[1] != self.dim:
            raise ValueError(f"размерность запроса {q.shape[1]} не совпадает с индексом {self.dim}")
        if self.metric == "cosine":
            zero = np.linalg.norm(q, axis=1) == 0
            if zero.any():
                raise ValueError(f"нулевой вектор у запроса {ids[int(np.argmax(zero))]}: косинус не определён")
        return self._run([(h, _vec_text(r)) for h, r in zip(ids, q)], "new", k, threshold, exclude_self=False)

    def query_all(self, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи всех хостов таблицы (в режиме cosine — кроме хостов с нулевым вектором)."""
        cond = " WHERE norm > 0" if self.metric == "cosine" else ""
        ids = [r[0] for r in self.conn.execute(f"SELECT host_id FROM {self._t}{cond} ORDER BY pos").fetchall()]
        return self.query_hosts(ids, k, threshold)

    # ---- ядро ----------------------------------------------------------------------------------------
    def _run(self, queries, kind, k, threshold, exclude_self) -> pd.DataFrame:
        if int(k) != k or k < 1:
            raise ValueError("k должно быть целым числом >= 1")
        k = int(k)
        if self.approx and k + 1 > MAX_EF_SEARCH:
            raise ValueError(f"в приближённом режиме k не больше {MAX_EF_SEARCH - 1} (предел hnsw.ef_search в pgvector); "
                             "для большего k используйте --exact")
        cos = self.metric == "cosine"
        col = score_column(self.metric)
        op = OPERATOR[self.metric]
        columns = [*BASE_COLUMNS, col]
        parts = []
        for qid, qtext in queries:
            with self.conn.transaction():
                if self.approx:
                    # индекс отдаёт не больше ef_search кандидатов: берём с запасом на исключаемый хост
                    self.conn.execute(f"SET LOCAL hnsw.ef_search = {min(MAX_EF_SEARCH, max(self.ef_search, k + 1))}")
                    sql = (f"SELECT host_id, vector {op} %(q)s::vector AS dist FROM {self._t} "
                           f"ORDER BY vector {op} %(q)s::vector LIMIT %(lim)s")
                    params = {"q": qtext, "lim": k + (1 if exclude_self else 0)}
                else:
                    self.conn.execute("SET LOCAL enable_indexscan = off")          # точный режим: индекс не использовать
                    where = " AND ".join(c for c in (["norm > 0"] if cos else []) + (["host_id <> %(self)s"] if exclude_self else []))
                    sql = (f"SELECT host_id, vector {op} %(q)s::vector AS dist FROM {self._t}"
                           f"{' WHERE ' + where if where else ''} ORDER BY dist, pos LIMIT %(lim)s")
                    params = {"q": qtext, "lim": k, "self": qid}
                rows = self.conn.execute(sql, params).fetchall()
            if self.approx and exclude_self:
                rows = [r for r in rows if r[0] != qid][:k]
            rows = [r for r in rows if r[1] is not None and r[1] == r[1]]       # NaN: косинус с нулевым вектором не определён
            hosts = [r[0] for r in rows]
            vals = np.array([r[1] for r in rows], dtype=float)
            if cos:
                vals = np.clip(1.0 - vals, -1.0, 1.0)
            keep = np.ones(len(vals), dtype=bool) if threshold is None else ((vals >= threshold) if cos else (vals <= threshold))
            hosts = [h for h, ok in zip(hosts, keep) if ok]
            vals = vals[keep]
            parts.append(pd.DataFrame({"query_host": qid, "query_kind": kind, "rank": np.arange(1, len(hosts) + 1),
                                       "neighbor_host": hosts, col: vals}))
        if not parts:
            return pd.DataFrame(columns=columns)
        return pd.concat(parts, ignore_index=True)[columns]
