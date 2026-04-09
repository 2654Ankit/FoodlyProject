"""
app.py — ShopBot Agentic Chatbot
──────────────────────────────────
Streamlit UI for the LangGraph-powered agentic chatbot.

Run:
    streamlit run app.py
"""

import time
import json
import traceback

import streamlit as st
import plotly.io as pio
import plotly.graph_objects as go

# ── Bootstrap ──────────────────────────────────────────────────────────────────

import config

try:
    config.validate()
except EnvironmentError as e:
    st.error(f"⚠️ Configuration Error: {e}")
    st.info("Copy `.env.example` to `.env` and fill in your `GOOGLE_API_KEY`.")
    st.stop()

# Lazy imports after config validation
from database import init_db
from graph.orchestrator import orchestrator, MainState
from langchain_core.messages import HumanMessage, AIMessage
from mlflow_tracking.tracker import setup_mlflow, log_turn
import mlflow

# ── One-time init ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🗄️ Initialising database…")
def _init():
    init_db()
    setup_mlflow()
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    return True

_init()

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ShopBot — Agentic AI",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0f172a; }
  .intent-badge {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 12px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      margin-bottom: 6px;
  }
  .badge-order     { background:#dbeafe; color:#1d4ed8; }
  .badge-tracking  { background:#dcfce7; color:#15803d; }
  .badge-cancel    { background:#fee2e2; color:#dc2626; }
  .badge-analytics { background:#fef3c7; color:#d97706; }
  .badge-general   { background:#f3f4f6; color:#374151; }
  .metric-card {
      background: #1e293b;
      border-radius: 10px;
      padding: 14px 18px;
      margin: 6px 0;
      color: #f8fafc;
  }
</style>
""", unsafe_allow_html=True)

BADGE_MAP = {
    "order":     ("🛒 Order",     "badge-order"),
    "tracking":  ("📦 Tracking",  "badge-tracking"),
    "cancel":    ("❌ Cancel",    "badge-cancel"),
    "analytics": ("📊 Analytics", "badge-analytics"),
    "general":   ("💬 General",   "badge-general"),
}

# ── Session State ──────────────────────────────────────────────────────────────

def _reset_chat():
    st.session_state.chat_history  = []   # list of dicts: role, content, intent, charts
    st.session_state.lc_messages   = []   # LangChain message objects for graph state

if "chat_history" not in st.session_state:
    _reset_chat()

if "user_id" not in st.session_state:
    st.session_state.user_id = "user_001"

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://em-content.zobj.net/source/apple/354/shopping-cart_1f6d2.png", width=52)
    st.title("ShopBot")
    st.caption("Agentic AI — LangGraph + Gemini")
    st.divider()

    # User selector
    st.subheader("👤 User")
    user_options = ["user_001", "user_002", "user_003", "user_admin"]
    selected_user = st.selectbox("Switch user", user_options,
                                  index=user_options.index(st.session_state.user_id))
    if selected_user != st.session_state.user_id:
        st.session_state.user_id = selected_user

    admin_mode = st.session_state.user_id == "user_admin"
    if admin_mode:
        st.success("🔑 Admin mode — Analytics unlocked")

    st.divider()

    # Architecture info
    st.subheader("🏗️ Architecture")
    st.markdown("""
    ```
    UI (Streamlit)
       ↓
    Intent Classifier (Gemini)
       ↓
    LangGraph Orchestrator
       ↓
    ┌──────┬──────┬──────┬────────┐
    │Order │Track │Cancel│Analytic│
    └──────┴──────┴──────┴────────┘
       ↓
    Databricks Layer (SQLite mock)
       ↓
    MLflow Tracking
    ```
    """)

    st.divider()

    # DB mode badge
    db_label = "🗄️ SQLite Mock" if config.USE_MOCK_DB else "☁️ Databricks"
    st.info(f"**Database:** {db_label}")
    st.info(f"**LLM:** Gemini 1.5 Flash")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        _reset_chat()
        st.rerun()

    st.caption(f"MLflow → `{config.MLFLOW_TRACKING_URI}`")

# ── Main Area ─────────────────────────────────────────────────────────────────

st.title("🛒 ShopBot — Agentic Chatbot")
st.caption(
    "Powered by **LangGraph** · **Gemini 1.5 Flash** · **Databricks** (mock) · **MLflow**"
)

# Quick-action pills
col1, col2, col3, col4 = st.columns(4)
quick_actions = {
    col1: ("🛒 Browse Items",       "Show me all available products"),
    col2: ("📦 My Orders",         f"Show my recent orders"),
    col3: ("📊 Revenue Report",     "Give me a revenue report for the last 30 days"),
    col4: ("❌ Cancel Help",        "How do I cancel an order?"),
}
for col, (label, prompt) in quick_actions.items():
    with col:
        if st.button(label, use_container_width=True):
            st.session_state._quick_prompt = prompt

# ── Chat History Render ────────────────────────────────────────────────────────

for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        if turn["role"] == "assistant" and turn.get("intent"):
            label, css = BADGE_MAP.get(turn["intent"], ("💬", "badge-general"))
            st.markdown(
                f'<span class="intent-badge {css}">{label}</span>',
                unsafe_allow_html=True
            )
        st.markdown(turn["content"])

        # Render Plotly charts stored in the turn
        for chart_json in turn.get("charts", []):
            try:
                fig = pio.from_json(chart_json)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

# ── Chat Input ────────────────────────────────────────────────────────────────

# Handle quick-action injection
injected = st.session_state.pop("_quick_prompt", None)

user_input = st.chat_input("Ask me about orders, tracking, cancellations, or analytics…")
if injected and not user_input:
    user_input = injected

if user_input:
    # ── Show user bubble ──────────────────────────────────────────────────────
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.lc_messages.append(HumanMessage(content=user_input))

    # ── Run Graph ─────────────────────────────────────────────────────────────
    with st.chat_message("assistant"):
        with st.spinner("🤖 Thinking…"):
            t_start = time.time()
            error_msg = ""
            intent    = "unknown"
            charts    = []
            response  = ""

            try:
                initial_state: MainState = {
                    "messages":    st.session_state.lc_messages,
                    "intent":      "",
                    "user_id":     st.session_state.user_id,
                    "chart_jsons": [],
                }
                result     = orchestrator.invoke(initial_state)
                intent     = result.get("intent", "general")
                charts     = result.get("chart_jsons", []) or []
                # Last AI message
                for m in reversed(result["messages"]):
                    if isinstance(m, AIMessage):
                        response = m.content
                        break

            except Exception as e:
                error_msg = str(e)
                response  = (
                    f"⚠️ An error occurred: {error_msg}\n\n"
                    "Please check your API key and try again."
                )
                traceback.print_exc()

            latency_ms = round((time.time() - t_start) * 1000, 1)

        # ── Render response ───────────────────────────────────────────────────
        if intent:
            label, css = BADGE_MAP.get(intent, ("💬", "badge-general"))
            st.markdown(
                f'<span class="intent-badge {css}">{label}</span>',
                unsafe_allow_html=True
            )

        st.markdown(response)

        for chart_json in charts:
            try:
                fig = pio.from_json(chart_json)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

        st.caption(f"⏱ {latency_ms} ms · Agent: {intent}")

    # ── Update session ────────────────────────────────────────────────────────
    st.session_state.lc_messages.append(AIMessage(content=response))
    st.session_state.chat_history.append({
        "role":    "assistant",
        "content": response,
        "intent":  intent,
        "charts":  charts,
    })

    # ── MLflow Logging ────────────────────────────────────────────────────────
    try:
        log_turn(
            user_id=st.session_state.user_id,
            user_message=user_input,
            intent=intent,
            agent=intent,
            response=response,
            latency_ms=latency_ms,
            chart_count=len(charts),
            error=error_msg,
        )
    except Exception:
        pass   # Don't crash the UI for MLflow failures
