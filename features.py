"""Chỉ báo kỹ thuật & tạo chuỗi — y hệt cell 3/5 của notebook."""
import numpy as np
import pandas as pd

FEATURES = ["open", "high", "low", "close", "volume", "sma", "macd", "macd_signal", "rsi"]
CLOSE_IDX = FEATURES.index("close")


def add_indicators(d: pd.DataFrame, sma_win: int = 20, rsi_win: int = 14) -> pd.DataFrame:
    d = d.copy()
    d["sma"] = d["close"].rolling(sma_win).mean()
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / rsi_win, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_win, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return d.dropna()[FEATURES]


def make_seq(arr: np.ndarray, idxs, step: int) -> np.ndarray:
    return np.stack([arr[i - step:i] for i in idxs])


def accuracy_metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    ae = np.abs(pred - actual)
    mape = float(np.mean(ae / actual) * 100)
    return {"accuracy": 100 - mape, "mae": float(ae.mean()),
            "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))), "mape": mape}
