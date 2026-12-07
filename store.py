"""Kho lịch sử dự báo (SQLite).

Ràng buộc 'chỉ dự báo đúng 1 lần' được ép ở TẦNG CƠ SỞ DỮ LIỆU:
UNIQUE(symbol, base_date) + INSERT OR IGNORE — không có câu lệnh UPDATE nào đổi giá trị dự báo.
Xóa trong lịch sử là XÓA MỀM (deleted=1): bản ghi biến mất khỏi giao diện/thống kê nhưng vẫn giữ 'khóa'
để phiên đó không bị dự báo lại.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager

import pandas as pd

import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  symbol TEXT NOT NULL,
  base_date TEXT NOT NULL,
  base_close REAL NOT NULL,
  target_date TEXT NOT NULL,
  pred_raw REAL NOT NULL,
  predicted REAL NOT NULL,
  clipped INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  actual REAL,
  actual_date TEXT,
  settled_at TEXT,
  backtest_acc REAL,
  epochs INTEGER,
  deleted INTEGER NOT NULL DEFAULT 0,
  UNIQUE(symbol, base_date)
);
"""


@contextmanager
def _conn():
    con = sqlite3.connect(C.DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with _conn() as con:
        con.executescript(SCHEMA)


def insert_forecast(row: dict) -> bool:
    """True nếu ghi mới thành công; False nếu phiên này đã được dự báo trước đó."""
    with _conn() as con:
        cur = con.execute(
            """INSERT OR IGNORE INTO forecasts
               (symbol, base_date, base_close, target_date, pred_raw, predicted, clipped,
                created_at, backtest_acc, epochs)
               VALUES (:symbol,:base_date,:base_close,:target_date,:pred_raw,:predicted,:clipped,
                       :created_at,:backtest_acc,:epochs)""", row)
        return cur.rowcount == 1


def get_forecast(symbol: str, base_date: str) -> dict | None:
    with _conn() as con:
        r = con.execute("SELECT * FROM forecasts WHERE symbol=? AND base_date=?", (symbol, base_date)).fetchone()
        return dict(r) if r else None


def list_forecasts() -> pd.DataFrame:
    with _conn() as con:
        df = pd.read_sql_query("SELECT * FROM forecasts WHERE deleted=0 ORDER BY created_at DESC, id DESC", con)
    return df


def pending_rows() -> list[dict]:
    with _conn() as con:
        return [dict(r) for r in con.execute("SELECT id, symbol, base_date FROM forecasts WHERE actual IS NULL")]


def settle(fid: int, actual: float, actual_date: str, when: str):
    with _conn() as con:
        con.execute("UPDATE forecasts SET actual=?, actual_date=?, settled_at=? WHERE id=? AND actual IS NULL",
                    (actual, actual_date, when, fid))


def hide(ids: list[int]) -> int:
    if not ids:
        return 0
    with _conn() as con:
        q = ",".join("?" * len(ids))
        return con.execute(f"UPDATE forecasts SET deleted=1 WHERE id IN ({q})", [int(i) for i in ids]).rowcount


def hide_all() -> int:
    with _conn() as con:
        return con.execute("UPDATE forecasts SET deleted=1 WHERE deleted=0").rowcount


def reset_everything():
    """Xóa vĩnh viễn toàn bộ (kể cả khóa) — thao tác quản trị, dùng khi muốn làm lại từ đầu."""
    with _conn() as con:
        con.execute("DELETE FROM forecasts")
