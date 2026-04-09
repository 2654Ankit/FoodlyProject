"""
agents/analytics_agent.py
──────────────────────────
Admin-only agent. Queries Databricks SQL Warehouse / SQLite for business
intelligence and returns both a text summary and a serialised Plotly figure.
"""

import json
from datetime import datetime, timedelta

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

import config
from database import fetch_all, fetch_one

SYSTEM_PROMPT = """You are the Admin Revenue Analytics Agent for ShopBot.

Your responsibilities:
1. Generate revenue reports (daily, weekly, monthly)
2. Identify best-selling products
3. Analyse order status distributions
4. Surface business insights and anomalies

Guidelines:
- Present numbers clearly with $ formatting
- Highlight trends (up/down arrows ↑↓)
- Mention if revenue is above/below 7-day average
- Keep summaries concise but insightful
- You are restricted to admin users only
"""

# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def get_revenue_summary(days: int = 30) -> str:
    """
    Get revenue summary for the past N days.
    Args:
        days: Number of past days to include (default 30)
    """
    rows = fetch_all(
        """SELECT rev_date, total_revenue, orders_count, avg_order_value
           FROM revenue
           ORDER BY rev_date DESC
           LIMIT ?""",
        [days]
    )
    if not rows:
        return "No revenue data available."

    total_rev   = sum(r["total_revenue"] for r in rows)
    total_orders= sum(r["orders_count"] for r in rows)
    avg_daily   = total_rev / len(rows) if rows else 0

    return json.dumps({
        "period_days":        days,
        "total_revenue":      f"${total_rev:,.2f}",
        "total_orders":       total_orders,
        "avg_daily_revenue":  f"${avg_daily:,.2f}",
        "avg_order_value":    f"${(total_rev/total_orders if total_orders else 0):,.2f}",
        "daily_breakdown":    rows[:7],   # last 7 days detail
    }, indent=2)


@tool
def get_top_products(limit: int = 5) -> str:
    """Get the top-selling products by total revenue."""
    rows = fetch_all(
        """SELECT item_name,
                  SUM(quantity) AS units_sold,
                  SUM(total)    AS revenue,
                  COUNT(*)      AS order_count
           FROM orders
           WHERE status != 'cancelled'
           GROUP BY item_name
           ORDER BY revenue DESC
           LIMIT ?""",
        [limit]
    )
    if not rows:
        return "No sales data yet."
    return json.dumps(rows, indent=2)


@tool
def get_order_status_distribution() -> str:
    """Get count of orders grouped by status."""
    rows = fetch_all(
        """SELECT status, COUNT(*) AS count, SUM(total) AS total_value
           FROM orders GROUP BY status ORDER BY count DESC"""
    )
    return json.dumps(rows, indent=2)


@tool
def get_category_revenue() -> str:
    """Revenue breakdown by product category."""
    rows = fetch_all(
        """SELECT ai.category,
                  SUM(o.quantity)  AS units_sold,
                  SUM(o.total)     AS revenue
           FROM orders o
           JOIN available_items ai ON o.item_id = ai.item_id
           WHERE o.status != 'cancelled'
           GROUP BY ai.category
           ORDER BY revenue DESC"""
    )
    return json.dumps(rows, indent=2)


ANALYTICS_TOOLS = [
    get_revenue_summary,
    get_top_products,
    get_order_status_distribution,
    get_category_revenue,
]

# ── Chart Builders ─────────────────────────────────────────────────────────────

def _build_revenue_chart() -> str:
    rows = fetch_all(
        "SELECT rev_date, total_revenue, orders_count FROM revenue ORDER BY rev_date ASC LIMIT 30"
    )
    if not rows:
        return ""
    df = pd.DataFrame(rows)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["rev_date"], y=df["total_revenue"],
        name="Revenue ($)", marker_color="#6366f1", opacity=0.85
    ))
    fig.add_trace(go.Scatter(
        x=df["rev_date"], y=df["orders_count"],
        name="Orders", yaxis="y2",
        line=dict(color="#f59e0b", width=2),
        mode="lines+markers"
    ))
    fig.update_layout(
        title="📈 Daily Revenue & Orders — Last 30 Days",
        xaxis_title="Date",
        yaxis=dict(title="Revenue ($)", tickprefix="$"),
        yaxis2=dict(title="Orders", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99),
        template="plotly_dark",
        height=380,
        margin=dict(l=50, r=50, t=60, b=40),
    )
    return fig.to_json()


def _build_top_products_chart() -> str:
    rows = fetch_all(
        """SELECT item_name, SUM(total) AS revenue
           FROM orders WHERE status != 'cancelled'
           GROUP BY item_name ORDER BY revenue DESC LIMIT 8"""
    )
    if not rows:
        return ""
    df = pd.DataFrame(rows)

    fig = px.bar(
        df, x="revenue", y="item_name", orientation="h",
        title="🏆 Top Products by Revenue",
        color="revenue",
        color_continuous_scale="Viridis",
        labels={"revenue": "Revenue ($)", "item_name": "Product"},
    )
    fig.update_layout(template="plotly_dark", height=360,
                      margin=dict(l=10, r=30, t=60, b=40), showlegend=False)
    fig.update_xaxes(tickprefix="$")
    return fig.to_json()


def _build_status_pie() -> str:
    rows = fetch_all(
        "SELECT status, COUNT(*) AS count FROM orders GROUP BY status"
    )
    if not rows:
        return ""
    df = pd.DataFrame(rows)

    fig = px.pie(
        df, names="status", values="count",
        title="📊 Order Status Distribution",
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_layout(template="plotly_dark", height=360,
                      margin=dict(l=10, r=10, t=60, b=40))
    return fig.to_json()


CHART_BUILDERS = {
    "revenue":  _build_revenue_chart,
    "products": _build_top_products_chart,
    "status":   _build_status_pie,
}

def get_charts_for_query(user_message: str) -> list[str]:
    """Heuristically decide which charts fit the user's question."""
    msg = user_message.lower()
    charts = []
    if any(w in msg for w in ["revenue", "sales", "money", "earning", "daily", "weekly"]):
        charts.append("revenue")
    if any(w in msg for w in ["product", "item", "top", "best", "selling"]):
        charts.append("products")
    if any(w in msg for w in ["status", "cancel", "deliver", "order", "distribution"]):
        charts.append("status")
    # Default: show all if keyword match fails
    if not charts:
        charts = list(CHART_BUILDERS.keys())
    return charts


# ── Agent Runner ──────────────────────────────────────────────────────────────

def run_analytics_agent(messages: list, user_id: str) -> tuple[str, list[str]]:
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.2,
    )
    system = f"{SYSTEM_PROMPT}\n\nCurrent user_id: {user_id}"
    agent  = create_react_agent(llm, ANALYTICS_TOOLS, state_modifier=system)
    result = agent.invoke({"messages": messages})
    response = result["messages"][-1].content

    # Build relevant charts
    last_user_msg = next(
        (m.content for m in reversed(messages) if hasattr(m, "type") and m.type == "human"),
        ""
    )
    chart_keys = get_charts_for_query(last_user_msg)
    chart_jsons = []
    for k in chart_keys:
        try:
            cj = CHART_BUILDERS[k]()
            if cj:
                chart_jsons.append(cj)
        except Exception:
            pass

    return response, chart_jsons or None
