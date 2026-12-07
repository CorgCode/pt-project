"""Командная строка: python -m app.search <команда> ... (подробности — в README.md).

Команды: load (загрузить пространство в базу), spaces (что загружено), index (индекс HNSW), drop (удалить пространство),
search (поиск).
Без команды работает как search.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from app.search.common import DEFAULT_K, METRICS, embeddings_file, read_vectors

COMMANDS = ("load", "spaces", "index", "drop", "search")


# ---- пространства на диске -----------------------------------------------------------------------------
def _folder(arg: str | None) -> Path:
    """Папка с эмбеддинг-пространством: путь, заданный явно."""
    if not arg:
        raise SystemExit("укажите папку с эмбеддинг-пространством: --space ПУТЬ")
    folder = Path(arg)
    if not folder.is_dir():
        raise SystemExit(f"нет папки {folder}")
    return folder


def _load(folder: Path, window: str) -> pd.DataFrame:
    path = embeddings_file(folder, window)
    if not path.exists():
        raise SystemExit(f"нет файла {path}")
    return read_vectors(path)


def _db_space(conn, arg: str | None, window: str) -> str:
    """Имя пространства в базе. Задано --space — берётся имя (у пути — имя последней папки). Не задано — единственное
    пространство, у которого загружено это окно; если таких нет или несколько, ошибка со списком."""
    if arg:
        return Path(arg).name
    names = [r[0] for r in conn.execute("SELECT space FROM search_spaces WHERE win = %s ORDER BY space", (window,)).fetchall()]
    if len(names) == 1:
        return names[0]
    if not names:
        raise SystemExit(f"в базе нет пространств с окном {window!r}: python -m app.search load --space ПАПКА")
    raise SystemExit(f"в базе несколько пространств ({', '.join(names)}): укажите --space ИМЯ")


# ---- разбор аргументов ---------------------------------------------------------------------------------
def _dsn(ap) -> None:
    ap.add_argument("--dsn", help="строка подключения к PostgreSQL (по умолчанию переменная PT_SEARCH_DSN или "
                                  "postgresql://search:search@127.0.0.1:5433/search)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m app.search", description="Ближайшие соседи хостов в эмбеддинг-пространстве "
                                 "(PostgreSQL + pgvector). Без команды — search.")
    sub = ap.add_subparsers(dest="command", required=True)

    ld = sub.add_parser("load", help="загрузить пространство из папки в базу")
    ld.add_argument("--space", required=True, help="папка с эмбеддинг-пространством (формат — в README)")
    ld.add_argument("--name", help="под каким именем сохранить в базе (по умолчанию имя папки)")
    ld.add_argument("--window", action="append", help="какое окно загрузить; можно повторять (по умолчанию train)")
    ld.add_argument("--all-windows", action="store_true", help="загрузить все окна, которые есть в папке")
    ld.add_argument("--index-metric", choices=METRICS, default="cosine",
                    help="под какую близость строить индекс HNSW после загрузки (по умолчанию cosine)")
    ld.add_argument("--no-index", action="store_true", help="не строить индекс HNSW (поиск будет точным перебором)")
    _dsn(ld)

    sp = sub.add_parser("spaces", help="показать, что загружено в базу")
    _dsn(sp)

    ix = sub.add_parser("index", help="создать или удалить индекс HNSW для приближённого поиска")
    ix.add_argument("--space", help="имя пространства в базе (если загружено одно — можно не указывать)")
    ix.add_argument("--window", default="train")
    ix.add_argument("--metric", choices=METRICS, default="cosine", help="под какую близость строить индекс")
    ix.add_argument("--m", type=int, default=16, help="HNSW m: связей на вершину")
    ix.add_argument("--ef-construction", type=int, default=64, help="HNSW ef_construction")
    ix.add_argument("--drop", action="store_true", help="удалить индекс")
    _dsn(ix)

    dr = sub.add_parser("drop", help="удалить пространство из базы")
    dr.add_argument("--space", required=True, help="имя пространства в базе")
    dr.add_argument("--window", help="удалить только это окно (по умолчанию — все окна пространства)")
    _dsn(dr)

    se = sub.add_parser("search", help="найти ближайших соседей")
    se.add_argument("--space", help="имя пространства в базе (если загружено одно — можно не указывать)")
    se.add_argument("--window", default="train", help="окно, по которому строится индекс: train или имя окна")
    se.add_argument("--metric", choices=METRICS, default="cosine",
                    help="cosine — по направлению вектора (по умолчанию), euclidean — по расстоянию, длина вектора важна")
    se.add_argument("--k", type=int, default=DEFAULT_K, help=f"сколько соседей на запрос (по умолчанию {DEFAULT_K})")
    se.add_argument("--min-cosine", type=float, help="только для cosine: не возвращать соседей с косинусом ниже порога")
    se.add_argument("--max-distance", type=float, help="только для euclidean: не возвращать соседей дальше порога")
    mode = se.add_mutually_exclusive_group()
    mode.add_argument("--exact", action="store_true", help="точный перебор всей таблицы вместо поиска по индексу HNSW")
    mode.add_argument("--approx", action="store_true", help="только по индексу HNSW; нет индекса — ошибка (по умолчанию: по индексу, "
                                                            "если он есть, иначе точный перебор)")
    se.add_argument("--ef-search", type=int, default=100, help="HNSW ef_search: шире — точнее и медленнее (по умолчанию 100)")
    who = se.add_argument_group("кого искать (одно из)")
    who.add_argument("--host", action="append", default=[], help="host_id; можно повторять")
    who.add_argument("--hosts-file", type=Path, help="файл со списком host_id, по одному в строке")
    who.add_argument("--all", action="store_true", help="соседи всех хостов индекса")
    who.add_argument("--vectors-file", type=Path, help="CSV host_id, emb_* с векторами новых хостов (в тех же координатах, что индекс)")
    se.add_argument("--query-window", help="брать вектор хоста из другого окна того же пространства "
                                           "(нужен признак SHARED_COORDINATES, если окно другое)")
    se.add_argument("--out", type=Path, help="сохранить результат: .csv (только таблица) или .json (с шапкой)")
    _dsn(se)
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["--help"]
    if argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "search")                                   # старый вызов без команды
    a = build_parser().parse_args(argv)
    try:
        {"load": _load_cmd, "spaces": _spaces_cmd, "index": _index_cmd, "drop": _drop_cmd,
         "search": _search_cmd}[a.command](a)
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"ошибка: {exc.args[0] if exc.args else exc}") from None


# ---- команды -------------------------------------------------------------------------------------------
def _load_cmd(a) -> None:
    from app.search.pgstore import MAX_HNSW_DIM, connect, create_index, load_space
    folder = _folder(a.space)
    name = a.name or folder.name
    if a.all_windows:
        windows = ["train"] + [p.stem for p in sorted(folder.glob("*.csv")) if p.name != "embeddings.csv"]
    else:
        windows = a.window or ["train"]
    shared = (folder / "SHARED_COORDINATES").exists()
    conn = connect(a.dsn)
    for w in windows:
        frame = _load(folder, w)
        n = load_space(conn, name, w, frame, shared, str(folder))
        print(f"загружено: пространство {name}, окно {w}, {n} хостов")
        if a.no_index:
            continue
        dim = frame.shape[1]
        if dim > MAX_HNSW_DIM:
            print(f"  индекс HNSW не строю: {dim} измерений, а pgvector поддерживает до {MAX_HNSW_DIM}; поиск будет точным")
            continue
        print(f"  индекс HNSW ({a.index_metric}): {create_index(conn, name, w, a.index_metric)}")


def _spaces_cmd(a) -> None:
    from app.search.pgstore import connect, list_spaces
    df = list_spaces(connect(a.dsn))
    print(df.to_string(index=False) if len(df) else "в базе ничего не загружено: python -m app.search load")


def _index_cmd(a) -> None:
    from app.search.pgstore import connect, create_index, drop_index
    conn = connect(a.dsn)
    name = _db_space(conn, a.space, a.window)
    if a.drop:
        drop_index(conn, name, a.window)
        print(f"индекс удалён: {name}, окно {a.window}")
    else:
        print(f"индекс создан: {create_index(conn, name, a.window, a.metric, a.m, a.ef_construction)} ({a.metric})")


def _drop_cmd(a) -> None:
    from app.search.pgstore import connect, drop_space
    windows = drop_space(connect(a.dsn), Path(a.space).name, a.window)
    print(f"удалено: пространство {Path(a.space).name}, окна: {', '.join(windows)}")


def _search_cmd(a) -> None:
    if a.metric == "cosine" and a.max_distance is not None:
        raise SystemExit("--max-distance работает только с --metric euclidean (для косинуса есть --min-cosine)")
    if a.metric == "euclidean" and a.min_cosine is not None:
        raise SystemExit("--min-cosine работает только с --metric cosine (для расстояния есть --max-distance)")
    threshold = a.min_cosine if a.metric == "cosine" else a.max_distance

    hosts = list(a.host)
    if a.hosts_file:
        hosts += [ln.strip() for ln in a.hosts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if sum([bool(hosts), a.all, a.vectors_file is not None]) != 1:
        raise SystemExit("укажите ровно одно из: --host/--hosts-file, --all, --vectors-file")
    if a.query_window and not hosts:
        raise SystemExit("--query-window работает вместе с --host / --hosts-file")

    from app.search.pgstore import PgIndex, connect, fetch_vectors
    conn = connect(a.dsn)
    name = _db_space(conn, a.space, a.window)
    index = PgIndex(conn, name, a.window, a.metric, False if a.exact else (True if a.approx else None), a.ef_search)
    shared, mode = index.shared, index.mode
    if index.fallback_note:
        print(f"* {index.fallback_note}", file=sys.stderr)
    other = lambda w, hs: fetch_vectors(conn, name, w, hs)                                 # noqa: E731

    kw = {"k": a.k, "threshold": threshold}
    if a.vectors_file:
        result = index.query_vectors(read_vectors(a.vectors_file), **kw)
    elif a.all:
        result = index.query_all(**kw)
    elif a.query_window and a.query_window != a.window:
        if not shared:
            raise SystemExit(f"у пространства {name} нет признака SHARED_COORDINATES: окна {a.window} и {a.query_window} "
                             "в разных координатах, вектор другого окна сравнивать с индексом нельзя")
        result = index.query_vectors(other(a.query_window, hosts), **kw)
    else:
        result = index.query_hosts(hosts, **kw)

    head = {"space": name, "index_window": a.window, "mode": mode, "metric": a.metric,
            "index_hosts": len(index), "dim": index.dim, "k": a.k, "threshold": threshold,
            "queries": int(result["query_host"].nunique()) if len(result) else 0}
    print(f"пространство {name}; индекс: окно {a.window}, {len(index)} хостов, {index.dim} чисел; "
          f"{a.metric}, {mode}; k={a.k}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.suffix == ".json":
            a.out.write_text(json.dumps({**head, "neighbors": result.to_dict("records")}, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            result.to_csv(a.out, index=False, float_format="%.6f")
        print(f"записано: {a.out} ({len(result)} строк)")
    else:
        print(result.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
