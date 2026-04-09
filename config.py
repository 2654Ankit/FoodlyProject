"""
config.py — Centralised configuration loaded from .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
LLM_MODEL: str = "gemini-1.5-flash"

# ── Database ──────────────────────────────────────────────────────────────────
USE_MOCK_DB: bool = os.getenv("USE_MOCK_DB", "true").lower() == "true"
MOCK_DB_PATH: str = os.getenv("MOCK_DB_PATH", "./agentic_chatbot.db")

DATABRICKS_HOST: str = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_HTTP_PATH: str = os.getenv("DATABRICKS_HTTP_PATH", "")
DATABRICKS_TOKEN: str = os.getenv("DATABRICKS_TOKEN", "")

# ── MLflow ────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "./mlflow_runs")
MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "agentic_chatbot_mvp")

# ── Validation ────────────────────────────────────────────────────────────────
def validate():
    if not GOOGLE_API_KEY:
        raise EnvironmentError("GOOGLE_API_KEY is not set. Add it to your .env file.")
    if not USE_MOCK_DB:
        missing = [k for k, v in {
            "DATABRICKS_HOST": DATABRICKS_HOST,
            "DATABRICKS_HTTP_PATH": DATABRICKS_HTTP_PATH,
            "DATABRICKS_TOKEN": DATABRICKS_TOKEN,
        }.items() if not v]
        if missing:
            raise EnvironmentError(f"Databricks mode requires: {missing}")
