FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# Refresh affected libraries from Debian security while the base digest stays pinned.
RUN apt-get update \
    && apt-get install -y --no-install-recommends --only-upgrade \
        zlib1g libzstd1 libssl3t64 openssl openssl-provider-legacy \
    && find /var/lib/apt/lists -type f -delete
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PT_DATA_DIR=/data
WORKDIR /srv/pt
COPY deploy/requirements.txt deploy/requirements.lock /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/requirements.lock \
    && groupadd --gid 10001 pt && useradd --uid 10001 --gid 10001 pt \
    && install -d -o 10001 -g 10001 -m 0700 /data
COPY app/__init__.py app/__init__.py
COPY app/operator app/operator
COPY noomo-ui noomo-ui
COPY deploy/alembic.ini deploy/alembic.ini
COPY deploy/alembic deploy/alembic
COPY deploy/export-static.py deploy/export-static.py
COPY deploy/bootstrap_user.py deploy/bootstrap_user.py
COPY deploy/inference/adapter.py deploy/inference/adapter.py
COPY hostquery/__init__.py hostquery/errors.py hostquery/schema.py hostquery/
RUN chmod -R a+rX /srv/pt
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "app.operator.web:from_environment", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--no-proxy-headers"]
