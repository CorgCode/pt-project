"""Create the first account from stdin; no password in argv, logs or images."""
import argparse
import os
from pathlib import Path
import sys

from sqlalchemy import select
from app.operator.database import DatabaseAccounts, connect_database, users


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("username")
    args = parser.parse_args()
    engine = connect_database(Path(os.environ["PT_DATABASE_URL_FILE"]).read_text().strip())
    try:
        with engine.connect() as db:
            exists = db.execute(select(users.c.id).where(users.c.name == args.username.strip().lower())).scalar_one_or_none()
        if exists:
            print("Account already exists; password preserved.")
            return
        password = sys.stdin.read().rstrip("\n")
        DatabaseAccounts(engine).add(args.username, password)
        print("Account created.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
