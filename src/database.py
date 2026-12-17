import sqlite3
import json
from pathlib import Path

DATABASE_PATH = Path(__file__).resolve().parent.parent / "database" / "complaints.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                complaint_id TEXT PRIMARY KEY,
                complaint_text TEXT NOT NULL,
                language TEXT NOT NULL,
                department TEXT,
                category TEXT,
                locality TEXT,
                ward TEXT,
                created_at TEXT,
                incident_group_id TEXT,
                embedding TEXT NOT NULL
            )
        """)


def insert_complaint(
    complaint_id,
    complaint_text,
    language,
    embedding,
    department=None,
    category=None,
    locality=None,
    ward=None,
    created_at=None,
    incident_group_id=None
):
    if len(embedding) != 2048:
        raise ValueError("Embedding must contain 2048 dimensions.")

    with get_connection() as connection:
        connection.execute("""
            INSERT OR REPLACE INTO complaints (
                complaint_id,
                complaint_text,
                language,
                department,
                category,
                locality,
                ward,
                created_at,
                incident_group_id,
                embedding
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            complaint_id,
            complaint_text,
            language,
            department,
            category,
            locality,
            ward,
            created_at,
            incident_group_id,
            json.dumps(embedding)
        ))


def get_all_complaints():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM complaints
            ORDER BY created_at DESC
        """).fetchall()

        complaints = []

        for row in rows:
            complaint = dict(row)
            complaint["embedding"] = json.loads(
                complaint["embedding"]
            )
            complaints.append(complaint)

        return complaints


def get_complaint_count():
    with get_connection() as connection:
        result = connection.execute("""
            SELECT COUNT(*) AS total FROM complaints
        """).fetchone()

        return result["total"]