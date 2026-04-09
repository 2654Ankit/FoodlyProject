"""
mlflow_tracking/tracker.py
───────────────────────────
Logs each conversation turn to MLflow:
  - Intent classification result
  - Agent used
  - Response latency
  - Token usage (estimated)
  - User feedback (thumbs up/down via session state)

Run `mlflow ui --backend-store-uri ./mlflow_runs` to view the dashboard.
"""

import time
import os
import mlflow
import config

# ── Setup ──────────────────────────────────────────────────────────────────────

def setup_mlflow():
    """Call once at app startup."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)


# ── Context Manager ───────────────────────────────────────────────────────────

class ConversationTurn:
    """
    Use as a context manager around a single chatbot invocation:

        with ConversationTurn(user_id="u1", intent="order") as t:
            result = orchestrator.invoke(...)
            t.set_response(result)
    """

    def __init__(self, user_id: str, user_message: str):
        self.user_id      = user_id
        self.user_message = user_message
        self.intent       = "unknown"
        self.agent        = "unknown"
        self.response     = ""
        self._start       = None
        self._run         = None

    def __enter__(self):
        self._start = time.time()
        self._run   = mlflow.start_run(nested=True)
        mlflow.log_params({
            "user_id":      self.user_id,
            "message_len":  len(self.user_message),
        })
        return self

    def set_intent(self, intent: str):
        self.intent = intent
        mlflow.log_param("intent", intent)

    def set_response(self, response: str, agent: str = ""):
        self.response = response
        self.agent    = agent or self.intent
        latency_ms    = round((time.time() - self._start) * 1000, 1)
        est_tokens    = (len(self.user_message) + len(response)) // 4

        mlflow.log_metrics({
            "latency_ms":    latency_ms,
            "response_len":  len(response),
            "est_tokens":    est_tokens,
        })
        mlflow.log_param("agent_used", self.agent)

    def log_feedback(self, thumbs_up: bool):
        mlflow.log_metric("user_feedback", 1.0 if thumbs_up else 0.0)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            mlflow.log_param("error", str(exc_val)[:200])
        mlflow.end_run()
        return False   # Don't suppress exceptions


# ── Simple function API ────────────────────────────────────────────────────────

def log_turn(
    user_id: str,
    user_message: str,
    intent: str,
    agent: str,
    response: str,
    latency_ms: float,
    chart_count: int = 0,
    error: str = "",
):
    """Log a completed turn without context manager."""
    with mlflow.start_run(nested=True):
        mlflow.log_params({
            "user_id":    user_id,
            "intent":     intent,
            "agent_used": agent,
        })
        mlflow.log_metrics({
            "latency_ms":   latency_ms,
            "response_len": len(response),
            "est_tokens":   (len(user_message) + len(response)) // 4,
            "chart_count":  chart_count,
            "has_error":    1 if error else 0,
        })
        if error:
            mlflow.log_text(error, "error.txt")
