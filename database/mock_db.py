"""
database/mock_db.py
──────────────────
SQLite mock that mirrors the Databricks Delta Tables schema.
Swap get_connection() with databricks_client.get_connection() to go live.

Tables
------
  available_items  — product catalogue
  orders           — customer orders
  revenue          — daily revenue aggregates (materialised)
"""

import sqlite3
import uuid
from datetime import datetime, timedelta
import random
import config

# ── Connection ─────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(config.MOCK_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


# ── Schema & Seed ──────────────────────────────────────────────────────────────

DDL = """
CREATE TABLE IF NOT EXISTS available_items (
    item_id     TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL,
    price       REAL NOT NULL,
    stock       INTEGER NOT NULL DEFAULT 0,
    description TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id           TEXT PRIMARY KEY,
    user_id            TEXT NOT NULL,
    item_id            TEXT NOT NULL,
    item_name          TEXT NOT NULL,
    quantity           INTEGER NOT NULL,
    price              REAL NOT NULL,
    total              REAL NOT NULL,
    status             TEXT NOT NULL DEFAULT 'confirmed',
    created_at         TEXT NOT NULL,
    estimated_delivery TEXT,
    tracking_id        TEXT,
    cancelled_at       TEXT,
    refund_status      TEXT
);

CREATE TABLE IF NOT EXISTS revenue (
    rev_date        TEXT PRIMARY KEY,
    total_revenue   REAL NOT NULL DEFAULT 0,
    orders_count    INTEGER NOT NULL DEFAULT 0,
    avg_order_value REAL NOT NULL DEFAULT 0
);
"""

SEED_ITEMS = [
    ("ITM-001", "Wireless Headphones",     "Electronics", 79.99,  45, "Noise-cancelling, 30hr battery"),
    ("ITM-002", "Mechanical Keyboard",     "Electronics", 129.99, 20, "TKL layout, RGB backlit"),
    ("ITM-003", "USB-C Hub 7-in-1",        "Electronics", 39.99,  60, "4K HDMI, PD charging"),
    ("ITM-004", "Ergonomic Office Chair",  "Furniture",   299.99, 10, "Lumbar support, mesh back"),
    ("ITM-005", "Standing Desk",           "Furniture",   449.99,  5, "Electric height adjustment"),
    ("ITM-006", "Running Shoes",           "Apparel",     89.99,  30, "Breathable, lightweight"),
    ("ITM-007", "Smart Watch Series 3",    "Electronics", 199.99, 15, "HR, GPS, sleep tracking"),
    ("ITM-008", "Laptop Backpack 30L",     "Accessories", 59.99,  50, "Water resistant, USB port"),
    ("ITM-009", "Cold Brew Coffee Kit",    "Kitchen",     34.99,  25, "64oz pitcher included"),
    ("ITM-010", "Yoga Mat Premium",        "Sports",      49.99,  35, "Non-slip, 6mm thick"),
]


def _seed(conn: sqlite3.Connection):
    # Items
    conn.executemany(
        "INSERT OR IGNORE INTO available_items VALUES (?,?,?,?,?,?)", SEED_ITEMS
    )

    # Orders spread across last 30 days
    statuses = ["confirmed", "confirmed", "shipped", "shipped", "delivered",
                "delivered", "delivered", "cancelled"]
    users    = ["user_001", "user_002", "user_003", "user_admin"]
    orders   = []
    for i in range(25):
        item       = random.choice(SEED_ITEMS)
        qty        = random.randint(1, 3)
        price      = item[3]
        total      = round(price * qty, 2)
        status     = random.choice(statuses)
        days_ago   = random.randint(0, 29)
        created_at = (datetime.now() - timedelta(days=days_ago)).isoformat()
        est_del    = (datetime.now() - timedelta(days=days_ago) + timedelta(days=5)).strftime("%Y-%m-%d")
        cancelled  = created_at if status == "cancelled" else None
        refund     = "refunded" if status == "cancelled" else None

        orders.append((
            f"ORD-{uuid.uuid4().hex[:8].upper()}",
            random.choice(users),
            item[0], item[1],
            qty, price, total,
            status, created_at, est_del,
            f"TRK-{uuid.uuid4().hex[:8].upper()}",
            cancelled, refund
        ))

    conn.executemany(
        """INSERT OR IGNORE INTO orders
           (order_id,user_id,item_id,item_name,quantity,price,total,
            status,created_at,estimated_delivery,tracking_id,cancelled_at,refund_status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        orders
    )

    # Revenue — last 30 days
    rev_rows = []
    for d in range(30):
        day    = (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d")
        cnt    = random.randint(3, 15)
        avg    = round(random.uniform(50, 300), 2)
        total  = round(cnt * avg, 2)
        rev_rows.append((day, total, cnt, avg))

    conn.executemany(
        "INSERT OR IGNORE INTO revenue VALUES (?,?,?,?)", rev_rows
    )
    conn.commit()


def init_db():
    """Idempotent — safe to call on every app start."""
    conn = get_connection()
    conn.executescript(DDL)
    _seed(conn)
    conn.close()


# ── Query Helpers ──────────────────────────────────────────────────────────────

def fetch_all(sql: str, params: list = []) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fetch_one(sql: str, params: list = []) -> dict | None:
    conn = get_connection()
    row = conn.execute(sql, params).fetchone()
    conn.close()
    return dict(row) if row else None


def execute_write(sql: str, params: list = []) -> int:
    """Returns lastrowid or rowcount."""
    conn = get_connection()
    cur = conn.execute(sql, params)
    conn.commit()
    result = cur.lastrowid
    conn.close()
    return result
