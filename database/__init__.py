"""
database/__init__.py
──────────────────────
Selects the correct backend based on USE_MOCK_DB env var.
All agents import from here so switching backends is a single env change.
"""
import config

if config.USE_MOCK_DB:
    from database.mock_db import fetch_all, fetch_one, execute_write, init_db
else:
    from database.databricks_client import fetch_all, fetch_one, execute_write, init_db

__all__ = ["fetch_all", "fetch_one", "execute_write", "init_db"]
