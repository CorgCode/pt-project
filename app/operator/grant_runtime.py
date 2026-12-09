"""Grant runtime DML after migrations, using the existing schema-owner secret."""
import os
from pathlib import Path
from sqlalchemy import text
from .database import connect_database


def main():
    engine = connect_database(Path(os.environ["PT_DATABASE_URL_FILE"]).read_text().strip())
    try:
        with engine.begin() as db:
            db.execute(text("GRANT SELECT, INSERT, UPDATE, DELETE ON users, sessions, workspaces, jobs TO pt_app"))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
