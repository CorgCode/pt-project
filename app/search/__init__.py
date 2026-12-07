"""Поиск ближайших соседей по готовому эмбеддинг-пространству хостов (PostgreSQL + pgvector).

Запуск: python -m app.search --help
"""
from app.search.pgstore import PgIndex, connect

__all__ = ["PgIndex", "connect"]
