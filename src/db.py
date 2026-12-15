import os
from pathlib import Path

import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_connection(dbname=None):
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=dbname or os.getenv("DB_NAME", "poster_db"),
        user=os.getenv("DB_USER", os.getenv("USER", "postgres")),
        password=os.getenv("DB_PASSWORD") or None,
    )


def resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p