"""Thu thập dữ liệu thời gian thực (VNDirect dchart) + làm sạch — theo cell 2 của notebook.

Cơ chế "luôn cập nhật":
  * lịch sử đầy đủ được cache 1 giờ,
  * 20 ngày gần nhất được tải lại mỗi vài giây và GHÉP đè lên lịch sử,
  * nến của hôm nay (nếu phiên chưa đóng, trước 15:05) tách riêng thành "live" — chỉ để hiển thị,
    KHÔNG bao giờ đưa vào huấn luyện / dự báo.
"""
from __future__ import annotations

import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import config as C

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Origin": "https://iboard.ssi.com.vn",
    "Referer": "https://iboard.ssi.com.vn/",
}
_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)

_cache: dict = {}
_cache_lock = threading.Lock()


def now_vn() -> pd.Timestamp:
    return pd.Timestamp.now(tz=C.TZ)


def _ttl_cache(key, ttl, fn):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _cache_lock:
        _cache[key] = (time.time(), val)
    return val


def clear_cache():
    with _cache_lock:
        _cache.clear()


# ------------------------------------------------------------------ nguồn dữ liệu
def _fetch_dchart(symbol: str, start: str, retries: int = 3) -> pd.DataFrame:
    from_ts = int(pd.Timestamp(start).tz_localize("UTC").timestamp())
    to_ts = int(time.time()) + 86400
    url = "https://dchart-api.vndirect.com.vn/dchart/history"
    params = {"resolution": "D", "symbol": symbol, "from": from_ts, "to": to_ts}
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = _SESSION.get(url, params=params, timeout=30)
            r.raise_for_status()
            js = r.json()
            if js.get("s") != "ok" or not js.get("t"):
                raise ValueError(f"Không có dữ liệu (status={js.get('s')})")
            n = len(js["t"])
            return pd.DataFrame({
                "date": pd.to_datetime(js["t"], unit="s", utc=True)
                          .tz_convert(C.TZ).tz_localize(None).normalize(),
                "open": js["o"], "high": js["h"], "low": js["l"], "close": js["c"],
                "volume": js.get("v") or [0] * n,
            })
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"{symbol}: {last_err}")


def _synthetic(symbol: str, start: str) -> pd.DataFrame:
    """Dữ liệu GIẢ LẬP (chỉ cho chế độ demo / thử ngoại tuyến). Nến hôm nay nhảy theo từng ~10 giây."""
    seed = zlib.crc32(symbol.encode())
    rng = np.random.default_rng(seed)
    now = now_vn()
    today = now.tz_localize(None).normalize()
    dates = pd.bdate_range("2013-01-02", today)
    if today.weekday() < 5 and now.hour < 9:
        dates = dates[:-1]
    n = len(dates)
    sigma = 0.009 if symbol == C.INDEX else 0.017
    rets = np.clip(rng.normal(0.0003, sigma, n) + 0.004 * np.sin(np.arange(n) / 40), -0.065, 0.065)
    end_level = 1650.0 if symbol == C.INDEX else 12 + (seed % 7000) / 100
    close = np.exp(np.cumsum(rets))
    close = close / close[-1] * end_level
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.lognormal(14 if symbol != C.INDEX else 19, 0.4, n)
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})
    if n and dates[-1] == today and (now.hour, now.minute) < C.MARKET_CLOSE_CLEAN:  # nến đang chạy
        r2 = np.random.default_rng(seed + int(time.time() // 10))
        prev = df["close"].iloc[-2]
        c = prev * (1 + np.clip(r2.normal(0, sigma / 2), -0.06, 0.06))
        df.loc[df.index[-1], ["open", "close"]] = [prev, c]
        df.loc[df.index[-1], "high"] = max(prev, c) * 1.002
        df.loc[df.index[-1], "low"] = min(prev, c) * 0.998
    return df[df["date"] >= pd.Timestamp(start)].reset_index(drop=True)


def fetch_raw(symbol: str, start: str) -> pd.DataFrame:
    return _synthetic(symbol, start) if C.DEMO else _fetch_dchart(symbol, start)


def clean_all(d: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch như notebook (không bỏ nến hôm nay — việc đó do split_live đảm nhiệm)."""
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d.replace(0, np.nan)
    d.loc[d["volume"].isna(), "volume"] = 0
    d = d.ffill().dropna()
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return d


def split_live(d: pd.DataFrame):
    """Tách nến hôm nay nếu phiên chưa hoàn tất -> (completed_df, live_dict | None)."""
    now = now_vn()
    if len(d) and d.index[-1].date() == now.date() and (now.hour, now.minute) < C.MARKET_CLOSE_CLEAN:
        live = d.iloc[-1].to_dict()
        live["date"] = d.index[-1]
        return d.iloc[:-1], live
    return d, None


# ------------------------------------------------------------------ API cho ứng dụng
def get_symbol_data(symbol: str) -> dict:
    """Dữ liệu mới nhất của 1 mã: lịch sử đã chốt + nến live + thời điểm cập nhật."""
    full = _ttl_cache(("full", symbol), C.FULL_TTL,
                      lambda: clean_all(fetch_raw(symbol, C.HISTORY_FROM)))
    start = (now_vn() - pd.Timedelta(days=C.RECENT_DAYS)).strftime("%Y-%m-%d")
    recent = _ttl_cache(("recent", symbol), C.RECENT_TTL,
                        lambda: clean_all(fetch_raw(symbol, start)))
    merged = pd.concat([full[full.index < recent.index.min()], recent]) if len(recent) else full
    completed, live = split_live(merged)
    return {"completed": completed, "live": live, "updated": now_vn()}


def get_recent(symbol: str, days: int | None = None) -> pd.DataFrame:
    days = days or C.RECENT_DAYS
    start = (now_vn() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    return _ttl_cache(("recent", symbol), C.RECENT_TTL, lambda: clean_all(fetch_raw(symbol, start)))


def market_snapshot(symbols=None) -> pd.DataFrame:
    """Bảng giá nhanh toàn rổ (song song)."""
    symbols = symbols or C.SYMBOLS

    def one(s):
        try:
            d = get_recent(s)
            completed, live = split_live(d)
            if live is not None:
                last, prev = live["close"], completed["close"].iloc[-1]
                vol = live["volume"]
            else:
                last, prev = d["close"].iloc[-1], d["close"].iloc[-2]
                vol = d["volume"].iloc[-1]
            return {"symbol": s, "sector": C.SECTOR.get(s, "Other"), "last": float(last), "prev": float(prev),
                    "pct": (last / prev - 1) * 100, "volume": float(vol), "live": live is not None}
        except Exception as e:  # noqa: BLE001
            return {"symbol": s, "sector": C.SECTOR.get(s, "Other"), "error": str(e)}

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, symbols))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ lịch phiên
def is_holiday(ts: pd.Timestamp) -> bool:
    return ts.strftime("%m-%d") in C.FIXED_HOLIDAYS or ts.strftime("%Y-%m-%d") in C.EXTRA_HOLIDAYS


def next_session(last_date) -> pd.Timestamp:
    d = pd.Timestamp(last_date).normalize() + pd.Timedelta(days=1)
    while d.weekday() >= 5 or is_holiday(d):
        d += pd.Timedelta(days=1)
    return d


def market_status() -> tuple[str, str]:
    """(nhãn, mức) — mức: open | break | closed."""
    n = now_vn()
    if n.weekday() >= 5 or is_holiday(n):
        return "Nghỉ giao dịch", "closed"
    hm = n.hour * 60 + n.minute
    if 9 * 60 <= hm < 11 * 60 + 30 or 13 * 60 <= hm < 15 * 60:
        return "Đang giao dịch", "open"
    if 11 * 60 + 30 <= hm < 13 * 60:
        return "Nghỉ trưa", "break"
    return ("Chưa mở cửa" if hm < 9 * 60 else "Đã đóng cửa"), "closed"
