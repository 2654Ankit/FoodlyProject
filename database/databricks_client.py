"""
database/databricks_client.py
──────────────────────────────
Drop-in replacement for mock_db when USE_MOCK_DB=false.
Uses databricks-sql-connector against a SQL Warehouse.

Usage:
    from database.databricks_client import fetch_all, fetch_one, execute_write, init_db
"""
import config
from databricks import sql as dbsql

_CONN_ARGS = {
    "server_hostname": config.DATABRICKS_HOST.replace("https://", ""),
    "http_path":       config.DATABRICKS_HTTP_PATH,
    "access_token":    config.DATABRICKS_TOKEN,
}

CATALOG = "hive_metastore"
SCHEMA  = "agentic_chatbot"


def _get_connection():
    return dbsql.connect(**_CONN_ARGS)


def init_db():
    """
    Create Delta tables if they don't exist.
    Run once during deployment or CI.
    """
    ddl_statements = [
        f"CREATE DATABASE IF NOT EXISTS {CATALOG}.{SCHEMA}",
        f"""
        CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.available_items (
            item_id     STRING,
            name        STRING,
            category    STRING,
            price       DOUBLE,
            stock       INT,
            description STRING
        ) USING DELTA
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.orders (
            order_id           STRING,
            user_id            STRING,
            item_id            STRING,
            item_name          STRING,
            quantity           INT,
            price              DOUBLE,
            total              DOUBLE,
            status             STRING,
            created_at         STRING,
            estimated_delivery STRING,
            tracking_id        STRING,
            cancelled_at       STRING,
            refund_status      STRING
        ) USING DELTA
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.revenue (
            rev_date        STRING,
            total_revenue   DOUBLE,
            orders_count    INT,
            avg_order_value DOUBLE
        ) USING DELTA
        """,
    ]
    with _get_connection() as conn:
        with conn.cursor() as cur:
            for stmt in ddl_statements:
                cur.execute(stmt)


def fetch_all(sql: str, params: list = []) -> list[dict]:
    # Replace ? placeholders with %s for Databricks
    sql = sql.replace("?", "%s")
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def fetch_one(sql: str, params: list = []) -> dict | None:
    rows = fetch_all(sql, params)
    return rows[0] if rows else None


def execute_write(sql: str, params: list = []) -> None:
    sql = sql.replace("?", "%s")
    with _get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
