import os
from urllib.parse import parse_qs, urlparse
from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()


def _is_production() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() == "production"


def _validate_and_normalize_database_url() -> tuple[str, bool, bool, bool]:
    """
    Validates DATABASE_URL, normalizes legacy postgres:// prefixes, enforces
    external PostgreSQL + TLS in production (never falling back to SQLite),
    and returns (normalized_url, is_sqlite, tls_enforced, pooler_detected).
    """
    is_prod = _is_production()
    raw_url = os.getenv("DATABASE_URL", "").strip()

    if is_prod and not raw_url:
        raise RuntimeError(
            "Production requires an external PostgreSQL DATABASE_URL (e.g. Supabase Session Pooler). "
            "Refusing to fall back to ephemeral SQLite."
        )

    if not raw_url:
        raw_url = "sqlite:///./dermai.db"

    if raw_url.startswith("postgres://"):
        raw_url = "postgresql+psycopg2://" + raw_url[len("postgres://") :]
    elif raw_url.startswith("postgresql://"):
        raw_url = "postgresql+psycopg2://" + raw_url[len("postgresql://") :]

    is_sqlite = raw_url.startswith("sqlite:")

    if is_prod:
        if is_sqlite:
            raise RuntimeError(
                "Production cannot use SQLite (ephemeral container storage loses accounts and data). "
                "Configure DATABASE_URL to point to Supabase PostgreSQL."
            )
        if not raw_url.startswith("postgresql+psycopg2://"):
            raise RuntimeError(
                "Production DATABASE_URL must use the PostgreSQL scheme (postgresql://...)."
            )
        lower_url = raw_url.lower()
        if any(marker in lower_url for marker in ("replace-with", "your-password", "[your-password]", "example.com")):
            raise RuntimeError("Production DATABASE_URL appears to contain an unconfigured placeholder.")

    tls_enforced = False
    pooler_detected = False

    if not is_sqlite:
        authority_and_rest = raw_url.split("://", 1)[1]
        if authority_and_rest.count("@") > 1 or "#" in authority_and_rest:
            raise RuntimeError(
                "DATABASE_URL contains an unescaped '@' or '#' character (likely in the password). "
                "URL-encode reserved password characters (e.g., '@' -> '%40', '#' -> '%23')."
            )
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower()
        pooler_detected = "pooler.supabase.com" in host
        qs = parse_qs(parsed.query)
        sslrootcert_env = os.getenv("DB_SSLROOTCERT", "").strip()
        default_sslmode = "verify-full" if (sslrootcert_env and os.path.isfile(sslrootcert_env)) else "require"
        sslmode = (qs.get("sslmode", [""])[0] or os.getenv("DB_SSLMODE", default_sslmode)).strip().lower()
        if is_prod and sslmode in {"disable", "allow", "prefer"}:
            raise RuntimeError(
                "Production PostgreSQL DATABASE_URL must enforce TLS (sslmode=require, verify-ca, or verify-full)."
            )
        tls_enforced = sslmode in {"require", "verify-ca", "verify-full"}

    return raw_url, is_sqlite, tls_enforced, pooler_detected


DATABASE_URL, IS_SQLITE, DB_TLS_ENFORCED, DB_POOLER_DETECTED = _validate_and_normalize_database_url()

if IS_SQLITE:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
else:
    parsed_pg = urlparse(DATABASE_URL)
    pg_qs = parse_qs(parsed_pg.query)
    sslrootcert_env = os.getenv("DB_SSLROOTCERT", "").strip()
    pg_connect_args: dict = {"connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT", "15"))}
    if "sslmode" not in pg_qs:
        default_pg_ssl = "verify-full" if (sslrootcert_env and os.path.isfile(sslrootcert_env)) else "require"
        pg_connect_args["sslmode"] = os.getenv("DB_SSLMODE", default_pg_ssl).strip().lower()
    if "sslrootcert" not in pg_qs and sslrootcert_env and os.path.isfile(sslrootcert_env):
        pg_connect_args["sslrootcert"] = sslrootcert_env

    engine = create_engine(
        DATABASE_URL,
        connect_args=pg_connect_args,
        pool_pre_ping=True,
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "300")),
        pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "2")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT", "15")),
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_database_backend_info() -> dict:
    """Returns non-sensitive database backend metadata (never leaks credentials or hosts)."""
    return {
        "backend": "sqlite" if IS_SQLITE else "postgresql",
        "persistent": not IS_SQLITE,
        "tls_enforced": DB_TLS_ENFORCED if not IS_SQLITE else False,
        "session_pooler": DB_POOLER_DETECTED if not IS_SQLITE else False,
    }


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
