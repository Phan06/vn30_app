"""Mô hình Transformer + huấn luyện/suy luận — bám sát cell 4/5 của notebook.

Khác biệt duy nhất so với notebook (để chạy được như một ứng dụng):
  * mô hình được LƯU (weights + min/max scaler) và dùng lại đến khi có >= RETRAIN_AFTER phiên mới,
  * dự báo cổ phiếu được kẹp trong biên độ ±7% của HOSE (giá thô vẫn được lưu lại).
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C
from features import CLOSE_IDX, FEATURES, accuracy_metrics, add_indicators, make_seq

TRAIN_LOCK = threading.Lock()   # chỉ huấn luyện 1 mô hình tại một thời điểm (tránh nghẽn CPU/RAM)


class PositionalEmbedding(layers.Layer):
    def __init__(self, T, d, **kw):
        super().__init__(**kw)
        self.T = T
        self.emb = layers.Embedding(T, d)

    def call(self, x):
        return x + self.emb(tf.range(self.T))


def build_transformer(T, F, d_model=64, heads=4, ff=128, blocks=4, drop=0.1):
    inp = layers.Input((T, F))
    x = layers.Dense(d_model)(inp)
    x = PositionalEmbedding(T, d_model)(x)
    for _ in range(blocks):
        a = layers.MultiHeadAttention(num_heads=heads, key_dim=d_model // heads, dropout=drop)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(drop)(a))
        f = layers.Dense(ff, activation="relu")(x)
        f = layers.Dropout(drop)(f)
        f = layers.Dense(d_model)(f)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(drop)(f))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(drop)(x)
    out = layers.Dense(1)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer="adam", loss="mean_squared_error")
    return m


def _paths(sym):
    return C.MODEL_DIR / f"{sym}.weights.h5", C.MODEL_DIR / f"{sym}.meta.json"


def load_meta(sym) -> dict | None:
    _, mp = _paths(sym)
    return json.loads(mp.read_text()) if mp.exists() else None


def load_eval(sym) -> dict | None:
    p = C.EVAL_DIR / f"{sym}.json"
    return json.loads(p.read_text()) if p.exists() else None


def all_evals() -> dict:
    out = {}
    for p in C.EVAL_DIR.glob("*.json"):
        try:
            out[p.stem] = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            pass
    return out


def next_price_limit(sym: str, base_close: float, raw: float) -> tuple[float, bool]:
    if sym == C.INDEX:
        return raw, False
    lo, hi = base_close * (1 - C.PRICE_LIMIT), base_close * (1 + C.PRICE_LIMIT)
    v = float(min(max(raw, lo), hi))
    return v, abs(v - raw) > 1e-9


def run_analysis(sym: str, completed: pd.DataFrame, progress=None, force: bool = False,
                 retrain_after: int | None = None) -> dict:
    """Huấn luyện (nếu cần) + đánh giá 78 phiên + dự báo phiên kế tiếp. `completed` = các phiên đã chốt."""
    df = add_indicators(completed)
    n = len(df)
    need = C.STEP + C.TEST_DAYS + (60 if C.DEMO else 200)
    if n < need:
        raise RuntimeError(f"{sym}: chỉ có {n} phiên, không đủ train/test (cần ≥ {need})")

    wpath, mpath = _paths(sym)
    meta = load_meta(sym)
    ra = C.RETRAIN_AFTER if retrain_after is None else retrain_after
    retrain = force or meta is None or not wpath.exists() or meta.get("features") != FEATURES
    if not retrain:
        after = int((df.index > pd.Timestamp(meta["train_end"])).sum())
        new_sessions = after - C.TEST_DAYS          # số phiên mới kể từ lần huấn luyện gần nhất
        retrain = (ra > 0 and new_sessions >= ra) or meta["train_end"] not in set(df.index.strftime("%Y-%m-%d"))

    if retrain:
        if progress: progress("Chờ lượt huấn luyện…", 0, None)
        with TRAIN_LOCK:
            n_train = n - C.TEST_DAYS
            mn, mx = df.values[:n_train].min(0), df.values[:n_train].max(0)
            sc = (df.values - mn) / np.where(mx - mn == 0, 1, mx - mn)
            tr_idx = range(C.STEP, n_train)
            Xtr, ytr = make_seq(sc, tr_idx, C.STEP), sc[list(tr_idx), CLOSE_IDX]
            keras.backend.clear_session()
            keras.utils.set_random_seed(C.SEED)
            m = build_transformer(C.STEP, len(FEATURES))
            cbs = [keras.callbacks.EarlyStopping(monitor="loss", patience=C.PATIENCE, restore_best_weights=True)]
            if progress:
                cbs.append(keras.callbacks.LambdaCallback(
                    on_epoch_end=lambda e, logs: progress("Đang huấn luyện Transformer", e + 1, logs.get("loss"))))
            h = m.fit(Xtr, ytr, epochs=min(C.EPOCHS, C.MAX_EPOCHS), batch_size=C.BATCH_SIZE,
                      callbacks=cbs, verbose=0)
            epochs = len(h.history["loss"])
            m.save_weights(wpath)
            meta = {"symbol": sym, "features": FEATURES, "min": mn.tolist(), "max": mx.tolist(),
                    "train_end": df.index[n_train - 1].strftime("%Y-%m-%d"), "n_train": n_train,
                    "data_end": df.index[-1].strftime("%Y-%m-%d"),
                    "train_start": df.index[0].strftime("%Y-%m-%d"), "epochs": epochs,
                    "final_loss": float(h.history["loss"][-1]),
                    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            mpath.write_text(json.dumps(meta))
    else:
        if progress: progress("Nạp mô hình đã huấn luyện", 0, None)
        keras.backend.clear_session()
        m = build_transformer(C.STEP, len(FEATURES))
        m.load_weights(wpath)

    mn, mx = np.array(meta["min"]), np.array(meta["max"])
    sc = (df.values - mn) / np.where(mx - mn == 0, 1, mx - mn)
    lo, hi = mn[CLOSE_IDX], mx[CLOSE_IDX]
    inv = lambda v: np.asarray(v).ravel() * (hi - lo) + lo  # noqa: E731

    te_idx = range(n - C.TEST_DAYS, n)
    Xte = make_seq(sc, te_idx, C.STEP)
    Xnext = sc[-C.STEP:][None, ...]
    actual = df["close"].values[n - C.TEST_DAYS:]
    pred = inv(m(Xte, training=False).numpy())
    nxt_raw = float(inv(m(Xnext, training=False).numpy())[0])
    last_close = float(df["close"].iloc[-1])
    nxt, clipped = next_price_limit(sym, last_close, nxt_raw)
    met = accuracy_metrics(actual, pred)

    res = {"symbol": sym, "n_sessions": n, "n_train": meta["n_train"], "epochs": meta["epochs"],
           "trained_now": retrain, "train_start": meta["train_start"], "train_end": meta["train_end"],
           "trained_at": meta["trained_at"], "data_end": meta.get("data_end", meta["train_end"]),
           "test_dates": [d.strftime("%Y-%m-%d") for d in df.index[n - C.TEST_DAYS:]],
           "actual": [float(x) for x in actual], "pred": [float(x) for x in pred],
           "last_date": df.index[-1].strftime("%Y-%m-%d"), "last_close": last_close,
           "next_raw": nxt_raw, "next": nxt, "clipped": clipped, **met}
    (C.EVAL_DIR / f"{sym}.json").write_text(json.dumps(res))
    return res
