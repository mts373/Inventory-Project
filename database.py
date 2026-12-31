import sqlite3
from pathlib import Path
from datetime import datetime
import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 scanned_at TEXT NOT NULL,
 input_type TEXT NOT NULL,
 object_count INTEGER NOT NULL,
 gap_count INTEGER NOT NULL,
 status TEXT NOT NULL,
 confidence REAL NOT NULL
);
"""

def _connect(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path))

def init_db(db_path):
    with _connect(db_path) as con:
        con.execute(_SCHEMA)

def save_scan(db_path, input_type, object_count, gap_count, status, confidence):
    with _connect(db_path) as con:
        con.execute("INSERT INTO scans(scanned_at,input_type,object_count,gap_count,status,confidence) VALUES(?,?,?,?,?,?)",
                    (datetime.now().astimezone().isoformat(timespec="seconds"), input_type, int(object_count), int(gap_count), status, float(confidence)))

def get_recent_scans(db_path, limit=100):
    with _connect(db_path) as con:
        return pd.read_sql_query("SELECT id, scanned_at, input_type, object_count, gap_count, status, confidence FROM scans ORDER BY id DESC LIMIT ?", con, params=(int(limit),))

def get_summary(db_path):
    with _connect(db_path) as con:
        row = con.execute("SELECT COUNT(*), SUM(CASE WHEN status='LOW STOCK' THEN 1 ELSE 0 END), AVG(object_count) FROM scans").fetchone()
    return {"total_scans": int(row[0] or 0), "low_stock_scans": int(row[1] or 0), "average_objects": round(float(row[2] or 0), 1)}
