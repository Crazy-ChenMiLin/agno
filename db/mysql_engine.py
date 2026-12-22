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

from sqlalchemy import Engine, create_engine, event


def _missing_business_vars() -> list[str]:
    return [
        name
        for name, value in (
            ("BUSINESS_MYSQL_HOST", getenv("BUSINESS_MYSQL_HOST")),
            ("BUSINESS_MYSQL_USER", getenv("BUSINESS_MYSQL_USER")),
            ("BUSINESS_MYSQL_DATABASE", getenv("BUSINESS_MYSQL_DATABASE")),
        )
        if not value
    ]


def build_business_db_url() -> str:
    """Build the business MySQL URL from environment variables.

    All connection details MUST come from the BUSINESS_MYSQL_* env vars —
    no business defaults are hard-coded here. When required vars are missing,
    a placeholder URL is returned so the platform can still start; the engine
    raises a clear error on the first connection attempt (see get_business_engine).
    """
    if _missing_business_vars():
        return "mysql+pymysql://unconfigured:unconfigured@127.0.0.1:3306/unconfigured"

    host = getenv("BUSINESS_MYSQL_HOST") or ""
    user = getenv("BUSINESS_MYSQL_USER") or ""
    database = getenv("BUSINESS_MYSQL_DATABASE") or ""
    password = getenv("BUSINESS_MYSQL_PASSWORD", "")
    port = getenv("BUSINESS_MYSQL_PORT", "3306")  # port/password have generic defaults

    return f"mysql+pymysql://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{int(port)}/{database}"


@lru_cache(maxsize=1)
def get_business_engine() -> Engine:
    """A read-only SQLAlchemy engine for the business database.

    pool_pre_ping drops stale connections after a MySQL restart; pool size is
    kept small. Callers pass this engine to SQLTools(db_engine=...), which only
    exposes list_tables / describe_table / run_sql_query.

    When BUSINESS_MYSQL_* vars are missing, the engine is still created (so the
    platform can boot) but fails with a clear RuntimeError on first use.
    """
    missing = _missing_business_vars()
    engine = create_engine(
        build_business_db_url(),
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=3,
        max_overflow=2,
    )
    if missing:
        message = (
            f"Missing required env var(s) for business DB: {', '.join(missing)}. "
            "Set them in .env before running SQL queries."
        )

        def _raise_unconfigured(dbapi_connection, connection_record) -> None:
            raise RuntimeError(message)

        event.listen(engine, "connect", _raise_unconfigured)
    return engine
