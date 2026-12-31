from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from exampredict.config import get_settings


CONNECT_TIMEOUT = 5            # seconds; without a running server a call must fail soon instead of hanging


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(get_settings().database_url(), pool_pre_ping=True, future=True,
                         connect_args={"connect_timeout": CONNECT_TIMEOUT})


@contextmanager
def session_scope() -> Iterator[Session]:
    session = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def health_check() -> dict[str, str]:
    with get_engine().connect() as conn:
        version = conn.execute(text("select version()")).scalar_one()
        db = conn.execute(text("select current_database()")).scalar_one()
    return {"database": db, "server_version": version}
