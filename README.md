# 🛒 ShopBot — Agentic Chatbot MVP

> **LangGraph + Gemini + Databricks (SQLite mock) + MLflow + Streamlit**

An end-to-end agentic chatbot system that classifies user intent and routes to specialised agents for order management, delivery tracking, cancellations, and revenue analytics.

---

## Architecture

```
┌─────────────────────────────────────┐
│        Streamlit  Web App           │
└──────────────────┬──────────────────┘
                   │
         ┌─────────▼──────────┐
         │  LLM Intent        │
         │  Classifier        │  ← Gemini 1.5 Flash (structured output)
         │  (Mosaic → Gemini) │
         └─────────┬──────────┘
                   │
      ┌────────────▼────────────┐
      │  LangGraph Orchestrator │
      │  (Stateful Agent Graph) │
      └──┬───┬───┬──────────┬──┘
         │   │   │          │
    ┌────▼┐ ┌▼───┐ ┌──────┐ ┌─────────────┐
    │Order│ │Track│ │Cancel│ │Admin Revenue│
    │Agent│ │Agent│ │Agent │ │Analytics    │
    └──┬──┘ └──┬──┘ └──┬───┘ └──────┬──────┘
       │       │        │             │
       └───────┴────────┴─────────────┘
                        │
             ┌──────────▼──────────┐
             │   Databricks Layer  │
             │  ┌───────┐ ┌──────┐ │
             │  │Delta  │ │SQL   │ │
             │  │Tables │ │Whouse│ │
             │  └───────┘ └──────┘ │
             └──────────┬──────────┘
                        │
             ┌──────────▼──────────┐
             │  MLflow Tracking    │
             │  (Experiment + Reg) │
             └─────────────────────┘
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone <repo>
cd agentic_chatbot
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=your_key_here
```

Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 3. Run

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### 4. View MLflow Dashboard

```bash
mlflow ui --backend-store-uri ./mlflow_runs
# Open http://localhost:5000
```

---

## Switching to Databricks

1. Set `USE_MOCK_DB=false` in your `.env`
2. Fill in `DATABRICKS_HOST`, `DATABRICKS_HTTP_PATH`, `DATABRICKS_TOKEN`
3. Run `python -c "from database.databricks_client import init_db; init_db()"` to create Delta tables
4. Restart the app

All agents import from `database/` which auto-selects the backend.

---

## Agents

| Agent | Intent | Capabilities |
|-------|--------|-------------|
| **Order Agent** | `order` | Browse catalogue, search items, place orders, view order details |
| **Tracking Agent** | `tracking` | Real-time status, milestones, delivery estimates |
| **Cancel Agent** | `cancel` | Eligibility check, order cancellation, refund tracking |
| **Analytics Agent** | `analytics` | Revenue reports, top products, order distribution (admin only) |

---

## Project Structure

```
agentic_chatbot/
├── app.py                      ← Streamlit UI entry point
├── config.py                   ← Centralised config / env vars
├── requirements.txt
├── .env.example
├── database/
│   ├── __init__.py             ← Auto-selects mock or Databricks
│   ├── mock_db.py              ← SQLite mock (schema mirrors Delta)
│   └── databricks_client.py   ← Databricks SQL Warehouse connector
├── agents/
│   ├── order_agent.py          ← ReAct agent: product & order tools
│   ├── tracking_agent.py       ← ReAct agent: tracking & status tools
│   ├── cancel_agent.py         ← ReAct agent: cancellation tools
│   └── analytics_agent.py      ← ReAct agent: revenue + Plotly charts
├── graph/
│   └── orchestrator.py         ← LangGraph StateGraph (intent → agent → END)
└── mlflow_tracking/
    └── tracker.py              ← MLflow experiment logging
```

---

## Sample Prompts

```
🛒  "Show me all available electronics"
🛒  "I want to buy 2 Wireless Headphones"
📦  "Where is my order ORD-XXXXXXXX?"
📦  "Track my package"
❌  "Cancel my last order"
❌  "I want a refund"
📊  "Show me revenue for the last 30 days"   (use user_admin)
📊  "What are the top selling products?"      (use user_admin)
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| LLM | Google Gemini 1.5 Flash |
| Agent Framework | LangChain + LangGraph |
| Intent Classification | Gemini structured output (Pydantic) |
| Database (mock) | SQLite (mirrors Databricks schema) |
| Database (prod) | Databricks SQL Warehouse + Delta Tables |
| Experiment Tracking | MLflow |
| Charts | Plotly |
| Config | python-dotenv |
