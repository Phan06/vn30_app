"""Điều phối dự báo nền (background) + chốt kết quả thực tế.

Đảm bảo "1 lần duy nhất" ở 3 lớp:
  1. kiểm tra bản ghi đã tồn tại (symbol, base_date) trước khi chạy,
  2. một job duy nhất cho mỗi mã tại một thời điểm (kể cả khi mở nhiều tab trình duyệt),
  3. UNIQUE + INSERT OR IGNORE ở SQLite — dù có race, giá trị đầu tiên là giá trị cuối cùng.
"""
from __future__ import annotations

import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

import config as C
import data as D
import store as S


class ForecastManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forecast")
        self.jobs: dict[str, dict] = {}
        self.retrain_after = C.RETRAIN_AFTER   # chính sách huấn luyện lại (UI cập nhật)
        self.finished = 0          # tăng mỗi khi 1 job kết thúc -> UI biết để vẽ lại

    # ---- trạng thái
    def job(self, sym) -> dict | None:
        with self._lock:
            j = self.jobs.get(sym)
            return dict(j) if j else None

    def active(self) -> list[str]:
        with self._lock:
            return [s for s, j in self.jobs.items() if j["state"] in ("queued", "running")]

    def _set(self, sym, **kw):
        with self._lock:
            self.jobs.setdefault(sym, {}).update(kw)

    # ---- yêu cầu dự báo
    def request(self, sym: str) -> str:
        """'started' | 'running' | 'exists' | 'error:...'"""
        try:
            completed = D.get_symbol_data(sym)["completed"]
        except Exception as e:  # noqa: BLE001
            return f"error:{e}"
        base_date = completed.index[-1].strftime("%Y-%m-%d")
        if S.get_forecast(sym, base_date):
            return "exists"
        with self._lock:
            j = self.jobs.get(sym)
            if j and j["state"] in ("queued", "running"):
                return "running"
            self.jobs[sym] = {"state": "queued", "msg": "Trong hàng đợi", "epoch": 0, "loss": None,
                              "base_date": base_date, "error": None,
                              "queued_at": datetime.now().strftime("%H:%M:%S")}
        self._pool.submit(self._run, sym, "forecast")
        return "started"

    def retrain(self, sym: str) -> str:
        """Huấn luyện lại ngay trên dữ liệu đến phiên mới nhất. KHÔNG tạo/ghi đè dự báo nào."""
        with self._lock:
            j = self.jobs.get(sym)
            if j and j["state"] in ("queued", "running"):
                return "running"
            self.jobs[sym] = {"state": "queued", "msg": "Trong hàng đợi (huấn luyện lại)", "epoch": 0, "loss": None,
                              "kind": "retrain", "error": None, "queued_at": datetime.now().strftime("%H:%M:%S")}
        self._pool.submit(self._run, sym, "retrain")
        return "started"

    def request_many(self, syms) -> int:
        return sum(1 for s in syms if self.request(s) == "started")

    def _run(self, sym, kind="forecast"):
        try:
            import pipeline as P  # nạp TensorFlow lười: UI khởi động nhanh
            self._set(sym, state="running", msg="Đang tải dữ liệu mới nhất")
            completed = D.get_symbol_data(sym)["completed"]
            base_date = completed.index[-1].strftime("%Y-%m-%d")
            if kind == "forecast" and S.get_forecast(sym, base_date):   # lớp bảo vệ 1
                self._set(sym, state="done", msg="Đã có dự báo")
                return

            def progress(msg, ep, loss):
                self._set(sym, msg=msg, epoch=ep, loss=loss)

            if kind == "retrain":
                P.run_analysis(sym, completed, progress, force=True)
                self._set(sym, state="done", msg=f"Đã huấn luyện lại đến phiên {base_date}")
                return
            res = P.run_analysis(sym, completed, progress, retrain_after=self.retrain_after)
            ok = S.insert_forecast({
                "symbol": sym, "base_date": base_date, "base_close": res["last_close"],
                "target_date": D.next_session(completed.index[-1]).strftime("%Y-%m-%d"),
                "pred_raw": res["next_raw"], "predicted": res["next"], "clipped": int(res["clipped"]),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "backtest_acc": res["accuracy"], "epochs": res["epochs"]})
            self._set(sym, state="done", msg="Hoàn tất" if ok else "Đã có dự báo (giữ nguyên bản đầu tiên)")
        except Exception as e:  # noqa: BLE001
            self._set(sym, state="error", msg="Lỗi", error=f"{e}", trace=traceback.format_exc())
        finally:
            with self._lock:
                self.finished += 1


def settle_pending() -> int:
    """Điền giá thực tế cho các dự báo đã có phiên kế tiếp được chốt. Trả về số bản ghi được cập nhật."""
    rows = S.pending_rows()
    if not rows:
        return 0
    by_sym: dict[str, list[dict]] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(r)
    n = 0
    for sym, rs in by_sym.items():
        try:
            completed = D.get_symbol_data(sym)["completed"]
        except Exception:  # noqa: BLE001
            continue
        for r in rs:
            after = completed[completed.index > pd.Timestamp(r["base_date"])]
            if len(after):
                S.settle(r["id"], float(after["close"].iloc[0]), after.index[0].strftime("%Y-%m-%d"),
                         datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                n += 1
    return n
