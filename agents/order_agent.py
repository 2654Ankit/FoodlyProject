"""
agents/order_agent.py
──────────────────────
Handles: browsing catalogue, placing orders, viewing order details.
Uses Gemini via LangChain tool-calling (ReAct loop through LangGraph).
"""

import json
import uuid
from datetime import datetime, timedelta

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

import config
from database import fetch_all, fetch_one, execute_write

# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are the Order Agent for ShopBot, an e-commerce assistant.

Your responsibilities:
1. Help users browse and discover products
2. Provide detailed product information
3. Place orders on behalf of users
4. Retrieve order details

Guidelines:
- Always confirm item name, quantity, and total price before placing an order
- Format prices with $ and 2 decimal places
- Show estimated delivery dates clearly
- Be friendly, concise, and helpful
- If a user asks for "order history" or "my orders", use get_user_orders tool
"""

# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def list_available_items() -> str:
    """List all products currently in stock with prices and descriptions."""
    items = fetch_all("SELECT * FROM available_items WHERE stock > 0 ORDER BY category, name")
    if not items:
        return "No items currently in stock."
    return json.dumps(items, indent=2)


@tool
def search_items(query: str) -> str:
    """Search products by name or category keyword."""
    rows = fetch_all(
        "SELECT * FROM available_items WHERE stock > 0 AND (LOWER(name) LIKE ? OR LOWER(category) LIKE ?)",
        [f"%{query.lower()}%", f"%{query.lower()}%"]
    )
    if not rows:
        return f"No products found matching '{query}'."
    return json.dumps(rows, indent=2)


@tool
def get_item_details(item_id: str) -> str:
    """Get full details for a specific product by its item_id."""
    item = fetch_one("SELECT * FROM available_items WHERE item_id = ?", [item_id])
    if not item:
        return f"Item '{item_id}' not found."
    return json.dumps(item, indent=2)


@tool
def place_order(user_id: str, item_id: str, quantity: int) -> str:
    """
    Place an order for the given user.
    Args:
        user_id:  The current user's ID (use exactly as provided in your instructions)
        item_id:  The item_id from the product catalogue
        quantity: Number of units to order (must be >= 1)
    """
    if quantity < 1:
        return "Error: Quantity must be at least 1."

    item = fetch_one("SELECT * FROM available_items WHERE item_id = ?", [item_id])
    if not item:
        return f"Error: Item '{item_id}' not found."
    if item["stock"] < quantity:
        return f"Error: Only {item['stock']} units of '{item['name']}' are available."

    order_id    = f"ORD-{uuid.uuid4().hex[:8].upper()}"
    tracking_id = f"TRK-{uuid.uuid4().hex[:8].upper()}"
    total       = round(item["price"] * quantity, 2)
    created_at  = datetime.now().isoformat()
    est_del     = (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d")

    execute_write(
        """INSERT INTO orders
           (order_id, user_id, item_id, item_name, quantity, price, total,
            status, created_at, estimated_delivery, tracking_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        [order_id, user_id, item_id, item["name"], quantity,
         item["price"], total, "confirmed", created_at, est_del, tracking_id]
    )
    execute_write(
        "UPDATE available_items SET stock = stock - ? WHERE item_id = ?",
        [quantity, item_id]
    )

    return json.dumps({
        "success":            True,
        "order_id":           order_id,
        "tracking_id":        tracking_id,
        "item":               item["name"],
        "quantity":           quantity,
        "unit_price":         f"${item['price']:.2f}",
        "total":              f"${total:.2f}",
        "status":             "confirmed",
        "estimated_delivery": est_del,
    }, indent=2)


@tool
def get_order_details(order_id: str) -> str:
    """Retrieve full details for a specific order by order_id."""
    order = fetch_one("SELECT * FROM orders WHERE order_id = ?", [order_id])
    if not order:
        return f"Order '{order_id}' not found."
    return json.dumps(order, indent=2)


@tool
def get_user_orders(user_id: str) -> str:
    """Get all orders placed by a specific user."""
    orders = fetch_all(
        "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC LIMIT 10",
        [user_id]
    )
    if not orders:
        return f"No orders found for user '{user_id}'."
    return json.dumps(orders, indent=2)


ORDER_TOOLS = [
    list_available_items,
    search_items,
    get_item_details,
    place_order,
    get_order_details,
    get_user_orders,
]

# ── Agent Runner ──────────────────────────────────────────────────────────────

def run_order_agent(messages: list, user_id: str) -> tuple[str, None]:
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.1,
    )
    system = f"{SYSTEM_PROMPT}\n\nCurrent user_id: {user_id}  (always pass this when calling place_order or get_user_orders)"
    agent  = create_react_agent(llm, ORDER_TOOLS, state_modifier=system)
    result = agent.invoke({"messages": messages})
    return result["messages"][-1].content, None
