"""Checksum validated embedding results without changing their coordinates."""

import hashlib
import json

import sqlalchemy as sa
from alembic import op

revision = "0004_embedding_integrity"
down_revision = "0003_embeddings"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("jobs", sa.Column("result_sha256", sa.String(64), nullable=True))
    table = sa.table("jobs", sa.column("id", sa.String), sa.column("result", sa.JSON),
                     sa.column("result_sha256", sa.String))
    connection = op.get_bind()
    for row in connection.execute(sa.select(table.c.id, table.c.result)):
        if row.result is not None:
            try:
                data = json.dumps(row.result, sort_keys=True, ensure_ascii=True,
                                  separators=(",", ":"), allow_nan=False).encode()
            except (ValueError, TypeError):
                continue  # Invalid legacy results remain unreadable.
            connection.execute(table.update().where(table.c.id == row.id).values(
                result_sha256=hashlib.sha256(data).hexdigest()))


def downgrade():
    op.drop_column("jobs", "result_sha256")
