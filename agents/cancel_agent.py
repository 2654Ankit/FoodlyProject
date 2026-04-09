"""
agents/cancel_agent.py
───────────────────────
Handles: order cancellations, refund requests, cancellation policy.
"""

import json
from datetime import datetime

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

import config
from database import fetch_one, execute_write

SYSTEM_PROMPT = """You are the Cancellation & Refund Agent for ShopBot.

Your responsibilities:
1. Process order cancellation requests
2. Initiate refund workflows
3. Explain cancellation/refund policy
4. Check if an order is eligible for cancellation

Cancellation Policy:
- Orders in "confirmed" status: can be cancelled with full refund
- Orders in "shipped" status: can request cancellation but refund takes 5-7 days
- Orders in "delivered" status: return window is 30 days, refund in 7-10 days
- Already "cancelled" orders: no further action needed

Guidelines:
- Always verify the order belongs to the requesting user before cancelling
- Be empathetic and professional
- Clearly state refund timelines
- Ask for confirmation before processing cancellation
"""

# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def check_cancellation_eligibility(order_id: str, user_id: str) -> str:
    """Check whether an order can be cancelled and what the refund policy is."""
    order = fetch_one(
        "SELECT * FROM orders WHERE order_id = ? AND user_id = ?",
        [order_id, user_id]
    )
    if not order:
        return f"Order '{order_id}' not found for user '{user_id}'."

    status = order["status"]

    if status == "cancelled":
        return json.dumps({
            "eligible":  False,
            "reason":    "Order is already cancelled.",
            "order_id":  order_id,
            "status":    status,
        })

    policy = {
        "confirmed": {"eligible": True,  "refund_timeline": "Immediate (1-2 business days)", "type": "Full refund"},
        "shipped":   {"eligible": True,  "refund_timeline": "5-7 business days after return",  "type": "Full refund on return"},
        "delivered": {"eligible": True,  "refund_timeline": "7-10 business days after return", "type": "Full refund within 30-day window"},
    }.get(status, {"eligible": False, "refund_timeline": "N/A", "type": "N/A"})

    return json.dumps({
        "order_id":        order_id,
        "item":            order["item_name"],
        "quantity":        order["quantity"],
        "total":           f"${order['total']:.2f}",
        "current_status":  status,
        **policy
    }, indent=2)


@tool
def cancel_order(order_id: str, user_id: str, reason: str = "Customer request") -> str:
    """
    Cancel an order and initiate a refund.
    Args:
        order_id: The order to cancel
        user_id:  Must match the order's user_id for security
        reason:   Cancellation reason (optional)
    """
    order = fetch_one(
        "SELECT * FROM orders WHERE order_id = ? AND user_id = ?",
        [order_id, user_id]
    )
    if not order:
        return f"Order '{order_id}' not found for user '{user_id}'."

    if order["status"] == "cancelled":
        return json.dumps({
            "success": False,
            "message": "Order is already cancelled.",
            "refund_status": order.get("refund_status", "N/A")
        })

    cancelled_at = datetime.now().isoformat()
    refund_status = "refund_initiated"

    execute_write(
        """UPDATE orders
           SET status='cancelled', cancelled_at=?, refund_status=?
           WHERE order_id=?""",
        [cancelled_at, refund_status, order_id]
    )

    # Return stock
    execute_write(
        "UPDATE available_items SET stock = stock + ? WHERE item_id = ?",
        [order["quantity"], order["item_id"]]
    )

    timeline = {
        "confirmed": "1-2 business days",
        "shipped":   "5-7 business days after return",
        "delivered": "7-10 business days after return",
    }.get(order["status"], "5-7 business days")

    return json.dumps({
        "success":         True,
        "order_id":        order_id,
        "item":            order["item_name"],
        "refund_amount":   f"${order['total']:.2f}",
        "refund_status":   refund_status,
        "refund_timeline": timeline,
        "cancelled_at":    cancelled_at[:10],
        "reason":          reason,
    }, indent=2)


@tool
def get_refund_status(order_id: str) -> str:
    """Check the current refund status for a cancelled order."""
    order = fetch_one("SELECT * FROM orders WHERE order_id = ?", [order_id])
    if not order:
        return f"Order '{order_id}' not found."
    if order["status"] != "cancelled":
        return f"Order '{order_id}' is not cancelled (current status: {order['status']})."

    return json.dumps({
        "order_id":      order_id,
        "refund_status": order.get("refund_status") or "not_initiated",
        "refund_amount": f"${order['total']:.2f}",
        "cancelled_at":  (order.get("cancelled_at") or "")[:10],
    }, indent=2)


CANCEL_TOOLS = [check_cancellation_eligibility, cancel_order, get_refund_status]

# ── Agent Runner ──────────────────────────────────────────────────────────────

def run_cancel_agent(messages: list, user_id: str) -> tuple[str, None]:
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.1,
    )
    system = f"{SYSTEM_PROMPT}\n\nCurrent user_id: {user_id}"
    agent  = create_react_agent(llm, CANCEL_TOOLS, state_modifier=system)
    result = agent.invoke({"messages": messages})
    return result["messages"][-1].content, None
