from __future__ import annotations

import pytest

from exampredict.config import get_settings


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def corpus_ready(settings):
    """Integration tests need the local (git-ignored) corpus artifacts produced by `exampredict ingest`."""
    if not settings.manifest_path.exists() or not (settings.interim_dir / "segments.json").exists():
        pytest.skip("local corpus not ingested (run `exampredict ingest`)")
    return settings


@pytest.fixture(scope="session")
def db_engine():
    try:
        from exampredict.db.session import get_engine, health_check

        health_check()
        return get_engine()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PostgreSQL not reachable: {exc}")
