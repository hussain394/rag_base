"""
feedback_db.py  (Phase 5 — Feedback & Analytics)
-------------------------------------------------
Job: persist user feedback (thumbs up/down) and query logs to a local
SQLite database so the analytics dashboard can visualise trends.

WHY SQLITE:
  - Zero setup: stdlib module, no server, single file
  - Survives Streamlit reruns (unlike st.session_state)
  - Easy to inspect with any SQLite viewer
  - Deployable on Hugging Face Spaces (ephemeral, but shows the pattern)
"""

import sqlite3
import json
from datetime import datetime

DB_PATH = "feedback.db"


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they do not exist."""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS query_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          TEXT    NOT NULL,
            question    TEXT    NOT NULL,
            query_label TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            answer      TEXT    NOT NULL,
            latency_ms  INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            ts        TEXT    NOT NULL,
            query_id  INTEGER NOT NULL,
            vote      TEXT    NOT NULL   -- 'up' or 'down'
        )
    """)
    conn.commit()
    conn.close()


def log_query(question: str, query_label: str, confidence: float,
              answer: str, latency_ms: int = 0) -> int:
    """Insert a query record and return its row id."""
    conn = _get_conn()
    cur = conn.execute(
        "INSERT INTO query_log (ts, question, query_label, confidence, answer, latency_ms) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), question, query_label,
         confidence, answer, latency_ms),
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return row_id


def log_feedback(query_id: int, vote: str):
    """Record a thumbs-up or thumbs-down for a specific query."""
    conn = _get_conn()
    conn.execute(
        "INSERT INTO feedback (ts, query_id, vote) VALUES (?, ?, ?)",
        (datetime.utcnow().isoformat(), query_id, vote),
    )
    conn.commit()
    conn.close()


# ------------------------------------------------------------------ #
# Analytics queries                                                   #
# ------------------------------------------------------------------ #

def get_query_volume(days: int = 7) -> list[dict]:
    """Queries per day over the last N days."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT DATE(ts) as day, COUNT(*) as count
        FROM query_log
        WHERE ts >= DATE('now', ?)
        GROUP BY DATE(ts)
        ORDER BY day
    """, (f"-{days} days",)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_label_distribution() -> list[dict]:
    """Count of each query_label type."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT query_label, COUNT(*) as count
        FROM query_log
        GROUP BY query_label
        ORDER BY count DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_feedback_summary() -> dict:
    """Total thumbs up and thumbs down."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT vote, COUNT(*) as count
        FROM feedback
        GROUP BY vote
    """).fetchall()
    conn.close()
    result = {"up": 0, "down": 0}
    for r in rows:
        result[r["vote"]] = r["count"]
    return result


def get_recent_queries(limit: int = 20) -> list[dict]:
    """Most recent queries with feedback status."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT q.id, q.ts, q.question, q.query_label, q.confidence,
               q.latency_ms,
               (SELECT vote FROM feedback f WHERE f.query_id = q.id
                ORDER BY f.id DESC LIMIT 1) as last_vote
        FROM query_log q
        ORDER BY q.id DESC
        LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_avg_confidence_by_label() -> list[dict]:
    """Average classifier confidence per label."""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT query_label, ROUND(AVG(confidence), 3) as avg_conf, COUNT(*) as n
        FROM query_log
        GROUP BY query_label
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# Init on import
init_db()
