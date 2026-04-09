"""
graph/orchestrator.py
──────────────────────
LangGraph StateGraph that:
  START → classify_intent → [order | tracking | cancel | analytics] → END

State carries messages + intent + user_id + chart_jsons.
The intent classifier uses Gemini structured output.
Each agent node runs its specialised ReAct agent and writes the AI reply.
"""

from typing import Annotated, Literal, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

import config
from agents.order_agent     import run_order_agent
from agents.tracking_agent  import run_tracking_agent
from agents.cancel_agent    import run_cancel_agent
from agents.analytics_agent import run_analytics_agent

# ── State ─────────────────────────────────────────────────────────────────────

class MainState(TypedDict):
    messages:    Annotated[list, add_messages]
    intent:      str
    user_id:     str
    chart_jsons: list   # list of Plotly JSON strings

# ── Intent Schema ─────────────────────────────────────────────────────────────

class Intent(BaseModel):
    intent: Literal["order", "tracking", "cancel", "analytics", "general"] = Field(
        description="The user's primary intent"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Classifier confidence 0-1")

INTENT_EXAMPLES = """
Examples:
  "I want to buy headphones"        → order
  "Where is my package?"            → tracking
  "Track order ORD-12345"           → tracking
  "Cancel my order please"          → cancel
  "I want a refund"                 → cancel
  "Show me revenue report"          → analytics
  "Top selling products"            → analytics
  "Hello / Hi / Thank you"          → general
"""

# ── Nodes ─────────────────────────────────────────────────────────────────────

def classify_intent_node(state: MainState) -> dict:
    """Uses Gemini structured output to classify user intent."""
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0,
    )
    structured = llm.with_structured_output(Intent)

    # Use the last human message for classification
    last_msg = ""
    for m in reversed(state["messages"]):
        if hasattr(m, "type") and m.type == "human":
            last_msg = m.content
            break
        if isinstance(m, dict) and m.get("role") == "human":
            last_msg = m.get("content", "")
            break

    result: Intent = structured.invoke([
        SystemMessage(content=f"""You are an intent classifier for an e-commerce chatbot.
Classify user messages into: order, tracking, cancel, analytics, general.
{INTENT_EXAMPLES}"""),
        HumanMessage(content=f"Classify: {last_msg}")
    ])
    return {"intent": result.intent}


def run_agent_node(state: MainState) -> dict:
    """Dispatches to the correct specialised agent based on classified intent."""
    intent   = state.get("intent", "general")
    messages = state["messages"]
    user_id  = state.get("user_id", "user_001")

    dispatch = {
        "order":     run_order_agent,
        "tracking":  run_tracking_agent,
        "cancel":    run_cancel_agent,
        "analytics": run_analytics_agent,
    }

    if intent in dispatch:
        response, charts = dispatch[intent](messages, user_id)
    else:
        response = (
            "👋 Hi! I'm ShopBot. I can help you with:\n"
            "- 🛒 **Placing orders** — Browse & buy products\n"
            "- 📦 **Tracking** — Delivery status & updates\n"
            "- ❌ **Cancellations** — Cancel & refund requests\n"
            "- 📊 **Analytics** — Revenue & business insights (admin)\n\n"
            "What would you like to do?"
        )
        charts = None

    return {
        "messages":    [AIMessage(content=response)],
        "chart_jsons": charts or [],
    }

# ── Graph ──────────────────────────────────────────────────────────────────────

def build_graph():
    wf = StateGraph(MainState)
    wf.add_node("classify_intent", classify_intent_node)
    wf.add_node("run_agent",       run_agent_node)

    wf.add_edge(START,            "classify_intent")
    wf.add_edge("classify_intent","run_agent")
    wf.add_edge("run_agent",       END)

    return wf.compile()


# Module-level compiled graph (imported by app.py)
orchestrator = build_graph()
