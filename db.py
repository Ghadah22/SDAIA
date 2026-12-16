
import sqlite3
from pathlib import Path
from datetime import datetime, date

import pandas as pd

DB_PATH = Path(__file__).parent / "elderdaily.db"


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS health_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at TEXT NOT NULL,
            metric TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT NOT NULL,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            reminder_date TEXT NOT NULL,
            reminder_time TEXT NOT NULL,
            notes TEXT DEFAULT '',
            done INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            provider TEXT DEFAULT '',
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS chat_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS daily_activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            activity TEXT NOT NULL,
            completed INTEGER DEFAULT 0,
            activity_date TEXT NOT NULL
        );
        """)

        count = conn.execute(
            "SELECT COUNT(*) FROM health_readings"
        ).fetchone()[0]

        if count == 0:
            conn.execute(
                """
                INSERT INTO health_readings
                (recorded_at, metric, value, unit, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="minutes"),
                    "ضغط الدم الانقباضي",
                    125,
                    "mmHg",
                    "بيانات تجريبية"
                )
            )


def get_dashboard_data():
    with connect() as conn:
        return {
            "readings": conn.execute(
                "SELECT COUNT(*) FROM health_readings"
            ).fetchone()[0],

            "reminders": conn.execute(
                """
                SELECT COUNT(*) FROM reminders
                WHERE reminder_date = ? AND done = 0
                """,
                (date.today().isoformat(),)
            ).fetchone()[0],

            "appointments": conn.execute(
                "SELECT COUNT(*) FROM appointments"
            ).fetchone()[0],

            "activities": conn.execute(
                "SELECT COUNT(*) FROM daily_activities WHERE completed = 1"
            ).fetchone()[0]
        }


def get_readings(limit=100):
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM health_readings
            ORDER BY recorded_at DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


def add_reading(metric, value, unit, notes=""):
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO health_readings
            (recorded_at, metric, value, unit, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="minutes"),
                metric,
                value,
                unit,
                notes
            )
        )


def get_reminders(today_only=False):
    with connect() as conn:
        if today_only:
            rows = conn.execute(
                """
                SELECT * FROM reminders
                WHERE reminder_date = ? AND done = 0
                ORDER BY reminder_time
                """,
                (date.today().isoformat(),)
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM reminders
                ORDER BY reminder_date, reminder_time
                """
            ).fetchall()

    return [dict(row) for row in rows]


def add_reminder(title, reminder_date, reminder_time, notes=""):
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO reminders
            (title, reminder_date, reminder_time, notes)
            VALUES (?, ?, ?, ?)
            """,
            (title, reminder_date, reminder_time, notes)
        )


def complete_reminder(reminder_id):
    with connect() as conn:
        conn.execute(
            "UPDATE reminders SET done = 1 WHERE id = ?",
            (reminder_id,)
        )


def get_appointments():
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM appointments
            ORDER BY appointment_date, appointment_time
            """
        ).fetchall()

    return [dict(row) for row in rows]


def add_appointment(
    title,
    provider,
    appt_date,
    appt_time,
    notes=""
):
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO appointments
            (title, provider, appointment_date, appointment_time, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (title, provider, appt_date, appt_time, notes)
        )


def get_chat_history(limit=30):
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM chat_log
            ORDER BY id DESC LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [dict(row) for row in reversed(rows)]


def save_chat(role, content):
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO chat_log (role, content, created_at)
            VALUES (?, ?, ?)
            """,
            (
                role,
                content,
                datetime.now().isoformat(timespec="seconds")
            )
        )
