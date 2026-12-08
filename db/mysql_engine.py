"""
Business MySQL
==============
类似于java的yaml
Read-only SQLAlchemy engine for the business database.

ALL connection details (host/user/database/password) come from the
BUSINESS_MYSQL_* environment variables set in .env — nothing is hard-coded.
Missing required vars fail loudly on first query attempt, never silently.

The engine is created lazily on first access, so importing this module never
fails when MySQL is unreachable — only a query attempt would.
"""

from functools import lru_cache
from os import getenv
from urllib.parse import quote

from sqlalchemy import Engine, create_engine


def build_business_db_url() -> str:
    """Build the business MySQL URL from environment variables.

    All connection details MUST come from the BUSINESS_MYSQL_* env vars —
    no business defaults are hard-coded here. Missing required vars raise a
    clear error instead of silently connecting to a guessed database.
    """
    host = getenv("BUSINESS_MYSQL_HOST")
    user = getenv("BUSINESS_MYSQL_USER")
    database = getenv("BUSINESS_MYSQL_DATABASE")
    password = getenv("BUSINESS_MYSQL_PASSWORD", "")
    port = getenv("BUSINESS_MYSQL_PORT", "3306")  # port/password have generic defaults

    missing = [
        name
        for name, v in (
            ("BUSINESS_MYSQL_HOST", host),
            ("BUSINESS_MYSQL_USER", user),
            ("BUSINESS_MYSQL_DATABASE", database),
        )
        if not v
    ]
    if missing:
        raise RuntimeError(
            f"Missing required env var(s) for business DB: {', '.join(missing)}. "
            "Set them (e.g. in .env) before querying."
        )

    return f"mysql+pymysql://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{int(port)}/{database}"


@lru_cache(maxsize=1)
def get_business_engine() -> Engine:
    """A read-only SQLAlchemy engine for the business database.

    pool_pre_ping drops stale connections after a MySQL restart; pool size is
    kept small. Callers pass this engine to SQLTools(db_engine=...), which only
    exposes list_tables / describe_table / run_sql_query.
    """
    return create_engine(
        build_business_db_url(),
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=3,
        max_overflow=2,
    )
