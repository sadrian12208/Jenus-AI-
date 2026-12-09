"""
Jenus AI — Memory System
Handles conversation history, persistent storage, and context management.
Uses SQLite for durable storage and in-memory cache for fast access.
"""

import sqlite3
import json
import os
import datetime
from pathlib import Path


# Database path
DB_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DB_DIR / "memory.db"
CHATLOG_PATH = DB_DIR / "ChatLog.json"


def _ensure_dirs():
    """Create data directory if it doesn't exist."""
    DB_DIR.mkdir(parents=True, exist_ok=True)


def _get_connection():
    """Get a SQLite connection with WAL mode for concurrency."""
    _ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Initialize database tables."""
    conn = _get_connection()
    cursor = conn.cursor()

    # Conversations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL DEFAULT (datetime('now')),
            metadata TEXT DEFAULT '{}'
        )
    """)

    # User preferences / learned knowledge
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT UNIQUE NOT NULL,
            value TEXT NOT NULL,
            category TEXT DEFAULT 'general',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    # Task history (what actions the AI performed)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS task_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_type TEXT NOT NULL,
            task_input TEXT NOT NULL,
            task_output TEXT,
            success INTEGER DEFAULT 1,
            timestamp TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)

    conn.commit()
    conn.close()


class Memory:
    """Manages conversation memory and persistent storage."""

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self._history: list[dict] = []
        init_db()
        self._load_recent_history()

    def _load_recent_history(self, limit: int = 50):
        """Load recent conversation history from DB."""
        conn = _get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """SELECT role, content FROM conversations
               WHERE session_id = ?
               ORDER BY id DESC LIMIT ?""",
            (self.session_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()
        # Reverse to get chronological order
        self._history = [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def add_message(self, role: str, content: str, metadata: dict | None = None):
        """Add a message to memory."""
        msg = {"role": role, "content": content}
        self._history.append(msg)

        # Persist to SQLite
        conn = _get_connection()
        conn.execute(
            """INSERT INTO conversations (session_id, role, content, metadata)
               VALUES (?, ?, ?, ?)""",
            (self.session_id, role, content, json.dumps(metadata or {}))
        )
        conn.commit()
        conn.close()

        # Also update JSON chatlog for backward compat
        self._save_chatlog()

    def get_history(self, limit: int = 30) -> list[dict]:
        """Get recent conversation history for context."""
        return self._history[-limit:]

    def get_formatted_history(self, limit: int = 20) -> list[dict]:
        """Get history formatted for Groq API."""
        history = self.get_history(limit)
        # Ensure alternating user/assistant pattern
        formatted = []
        for msg in history:
            if msg["role"] in ("user", "assistant"):
                formatted.append(msg)
        return formatted

    def clear_session(self):
        """Clear current session history."""
        conn = _get_connection()
        conn.execute(
            "DELETE FROM conversations WHERE session_id = ?",
            (self.session_id,)
        )
        conn.commit()
        conn.close()
        self._history = []
        self._save_chatlog()

    def _save_chatlog(self):
        """Save history to JSON file for backward compatibility."""
        _ensure_dirs()
        try:
            with open(CHATLOG_PATH, "w", encoding="utf-8") as f:
                json.dump(self._history, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    # --- Knowledge Store ---

    def store_knowledge(self, key: str, value: str, category: str = "general"):
        """Store a piece of knowledge/preference."""
        conn = _get_connection()
        conn.execute(
            """INSERT INTO knowledge (key, value, category, updated_at)
               VALUES (?, ?, ?, datetime('now'))
               ON CONFLICT(key) DO UPDATE SET value=?, updated_at=datetime('now')""",
            (key, value, category, value)
        )
        conn.commit()
        conn.close()

    def get_knowledge(self, key: str) -> str | None:
        """Retrieve stored knowledge."""
        conn = _get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM knowledge WHERE key = ?", (key,))
        row = cursor.fetchone()
        conn.close()
        return row[0] if row else None

    def get_all_knowledge(self, category: str | None = None) -> dict:
        """Get all stored knowledge, optionally filtered by category."""
        conn = _get_connection()
        cursor = conn.cursor()
        if category:
            cursor.execute(
                "SELECT key, value FROM knowledge WHERE category = ?", (category,)
            )
        else:
            cursor.execute("SELECT key, value FROM knowledge")
        rows = cursor.fetchall()
        conn.close()
        return {r[0]: r[1] for r in rows}

    # --- Task History ---

    def log_task(self, task_type: str, task_input: str,
                 task_output: str = "", success: bool = True):
        """Log a completed task."""
        conn = _get_connection()
        conn.execute(
            """INSERT INTO task_history (task_type, task_input, task_output, success)
               VALUES (?, ?, ?, ?)""",
            (task_type, task_input, task_output, int(success))
        )
        conn.commit()
        conn.close()


def get_realtime_info() -> str:
    """Get current date/time info string for AI context."""
    now = datetime.datetime.now()
    return (
        f"Current Date & Time Information:\n"
        f"Day: {now.strftime('%A')}\n"
        f"Date: {now.strftime('%d %B %Y')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}\n"
        f"Timezone: Local\n"
    )
