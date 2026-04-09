"""
agents/tracking_agent.py
─────────────────────────
Handles: real-time delivery status, order tracking, shipment updates.
"""

import json
import random
from datetime import datetime

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

import config
from database import fetch_all, fetch_one

SYSTEM_PROMPT = """You are the Tracking Agent for ShopBot.

Your responsibilities:
1. Look up the delivery status of any order
2. Provide estimated delivery dates
3. List all active orders for a user
4. Give clear, reassuring updates about shipments

Guidelines:
- Always show order_id, tracking_id, status, and estimated_delivery
- Use emojis for status: ✅ delivered, 🚚 shipped, 📦 confirmed, ❌ cancelled
- If an order is delayed, apologise and offer to escalate
- Format dates as human-readable (e.g., "April 14, 2026")
"""

# ── Simulated tracking milestones ──────────────────────────────────────────────

STATUS_MILESTONES = {
    "confirmed":  ["Order confirmed", "Payment processed", "Awaiting dispatch"],
    "shipped":    ["Order confirmed", "Payment processed", "Packed", "Picked up by courier", "In transit"],
    "delivered":  ["Order confirmed", "Payment processed", "Packed", "Picked up by courier", "In transit", "Out for delivery", "Delivered ✅"],
    "cancelled":  ["Order confirmed", "Payment processed", "Cancellation requested", "Order cancelled ❌"],
}

# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def track_order(order_id: str) -> str:
    """Track a specific order by its order_id. Returns status, tracking_id, and delivery milestones."""
    order = fetch_one("SELECT * FROM orders WHERE order_id = ?", [order_id])
    if not order:
        return f"Order '{order_id}' not found. Please check the order ID."

    milestones = STATUS_MILESTONES.get(order["status"], ["Status unknown"])
    result = {
        "order_id":           order["order_id"],
        "item":               order["item_name"],
        "quantity":           order["quantity"],
        "tracking_id":        order["tracking_id"],
        "status":             order["status"],
        "placed_on":          order["created_at"][:10],
        "estimated_delivery": order["estimated_delivery"],
        "milestones":         milestones,
    }
    if order["status"] == "delivered":
        result["delivered_on"] = order["estimated_delivery"]
    if order["status"] == "cancelled":
        result["cancelled_on"]   = (order.get("cancelled_at") or "")[:10]
        result["refund_status"]  = order.get("refund_status") or "not_applicable"

    return json.dumps(result, indent=2)


@tool
def track_by_tracking_id(tracking_id: str) -> str:
    """Track an order using its tracking_id (TRK-XXXXXXXX format)."""
    order = fetch_one("SELECT * FROM orders WHERE tracking_id = ?", [tracking_id])
    if not order:
        return f"No order found with tracking ID '{tracking_id}'."
    return track_order.invoke({"order_id": order["order_id"]})


@tool
def get_active_orders(user_id: str) -> str:
    """Get all active (non-cancelled) orders for a user."""
    orders = fetch_all(
        """SELECT order_id, item_name, quantity, total, status,
                  created_at, estimated_delivery, tracking_id
           FROM orders
           WHERE user_id = ? AND status != 'cancelled'
           ORDER BY created_at DESC""",
        [user_id]
    )
    if not orders:
        return f"No active orders found for user '{user_id}'."
    return json.dumps(orders, indent=2)


@tool
def get_order_history(user_id: str) -> str:
    """Get complete order history for a user including cancelled orders."""
    orders = fetch_all(
        "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC",
        [user_id]
    )
    if not orders:
        return f"No orders found for user '{user_id}'."
    return json.dumps(orders, indent=2)


TRACKING_TOOLS = [track_order, track_by_tracking_id, get_active_orders, get_order_history]

# ── Agent Runner ──────────────────────────────────────────────────────────────

def run_tracking_agent(messages: list, user_id: str) -> tuple[str, None]:
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.1,
    )
    system = f"{SYSTEM_PROMPT}\n\nCurrent user_id: {user_id}"
    agent  = create_react_agent(llm, TRACKING_TOOLS, state_modifier=system)
    result = agent.invoke({"messages": messages})
    return result["messages"][-1].content, None
