"""VN30 AI Forecast — ứng dụng Streamlit cho đồ án tốt nghiệp (Transformer dự báo giá đóng cửa phiên kế tiếp)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config as C
import data as D
import store as S
from service import ForecastManager, settle_pending

st.set_page_config(page_title="VN30 AI Forecast", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
S.init_db()

UP, DOWN, REF, ACCENT, VIOLET = "#22c55e", "#ef4444", "#f5b301", "#22d3ee", "#a78bfa"

# ============================================================ CSS
st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1500px}
#MainMenu,footer{visibility:hidden}
.hero{border-radius:22px;padding:26px 30px;margin-bottom:14px;position:relative;overflow:hidden;
  background:radial-gradient(1200px 300px at 0% 0%,rgba(34,211,238,.22),transparent 60%),
             radial-gradient(900px 300px at 100% 0%,rgba(167,139,250,.22),transparent 55%),
             linear-gradient(135deg,#10172e,#0b1020);
  border:1px solid rgba(255,255,255,.08)}
.hero h1{margin:0;font-size:2.0rem;font-weight:800;letter-spacing:-.5px;
  background:linear-gradient(90deg,#22d3ee,#a78bfa 60%,#f472b6);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{margin:6px 0 0;color:#93a0c0;font-size:.95rem}
.pill{display:inline-flex;align-items:center;gap:8px;padding:5px 12px;border-radius:999px;font-size:.8rem;font-weight:600;
  border:1px solid rgba(255,255,255,.12);background:rgba(255,255,255,.05)}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.dot.open{background:#22c55e;box-shadow:0 0 0 0 rgba(34,197,94,.7);animation:pulse 1.6s infinite}
.dot.break{background:#f5b301}.dot.closed{background:#64748b}
@keyframes pulse{70%{box-shadow:0 0 0 9px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
.card{border-radius:18px;padding:16px 18px;background:linear-gradient(180deg,rgba(255,255,255,.055),rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.08);height:100%}
.card .lbl{color:#8b97b8;font-size:.76rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600}
.card .val{font-size:1.75rem;font-weight:800;margin-top:4px;line-height:1.15}
.card .sub{color:#93a0c0;font-size:.82rem;margin-top:4px}
.up{color:#22c55e}.down{color:#ef4444}.ref{color:#f5b301}
.forecast{border-radius:22px;padding:22px 24px;border:1px solid rgba(34,211,238,.35);
  background:radial-gradient(600px 200px at 0% 0%,rgba(34,211,238,.18),transparent 60%),linear-gradient(180deg,#121a33,#0e1428)}
.forecast .big{font-size:2.6rem;font-weight:800;letter-spacing:-1px}
.lock{display:inline-block;padding:4px 10px;border-radius:8px;background:rgba(245,179,1,.14);color:#f5b301;font-weight:700;font-size:.78rem}
.note{color:#8b97b8;font-size:.8rem}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{border-radius:12px;padding:8px 16px;background:rgba(255,255,255,.04)}
.stTabs [aria-selected="true"]{background:rgba(34,211,238,.16)!important}
div[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1630,#0b1020)}
</style>
""", unsafe_allow_html=True)


# ============================================================ tiện ích
@st.cache_resource
def get_manager() -> ForecastManager:
    return ForecastManager()


MGR = get_manager()


def fmt(sym: str, v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.2f}"


def cls(v) -> str:
    return "up" if v > 0 else "down" if v < 0 else "ref"


def card(label, value, sub="", color=""):
    return f'<div class="card"><div class="lbl">{label}</div><div class="val {color}">{value}</div><div class="sub">{sub}</div></div>'


def style_fig(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=80, b=10), font=dict(family="Inter, sans-serif", size=12),
                      title=dict(y=.96, x=.01), legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                      hovermode="x unified")
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def sym_label(s):
    return "VNINDEX — Chỉ số VN-Index" if s == C.INDEX else f"{s} — {C.SECTOR[s]}"


# ============================================================ sidebar
with st.sidebar:
    st.markdown("### 📈 VN30 AI Forecast")
    st.caption("Transformer · 60 phiên → phiên kế tiếp")
    sym = st.selectbox("Mã theo dõi", C.SYMBOLS, format_func=sym_label, key="sym")
    refresh = st.slider("Chu kỳ cập nhật dữ liệu (giây)", 5, 60, 10, 5, key="refresh")
    auto = st.toggle("Tự động dự báo khi có phiên mới", value=True, key="auto",
                     help="Với mã đang chọn: nếu phiên mới nhất chưa có dự báo, hệ thống tự chạy ĐÚNG 1 lần.")
    pol = st.selectbox("Huấn luyện lại mô hình", ["Mỗi phiên mới (khuyến nghị)", "Mỗi 5 phiên", "Chỉ khi bấm tay"],
                       key="policy", help="Khi tạo dự báo cho phiên mới, mô hình được huấn luyện lại nếu đã có đủ số phiên mới "
                                          "kể từ lần train gần nhất. Dự báo đã tạo không bị ảnh hưởng.")
    MGR.retrain_after = {"Mỗi phiên mới (khuyến nghị)": 1, "Mỗi 5 phiên": 5, "Chỉ khi bấm tay": 0}[pol]
    st.divider()
    if st.button("⚡ Dự báo cả rổ (VN-Index + VN30)", use_container_width=True,
                 help="Xếp hàng dự báo cho mọi mã CHƯA có dự báo ở phiên mới nhất. Mã đã có sẽ bị bỏ qua."):
        st.toast(f"Đã xếp hàng {MGR.request_many(C.SYMBOLS)} mã", icon="⚡")
    if st.button("🔄 Làm mới cache dữ liệu", use_container_width=True):
        D.clear_cache()
        st.rerun()
    st.divider()
    if C.DEMO:
        st.warning("**CHẾ ĐỘ DEMO** — dữ liệu GIẢ LẬP, không phải thị trường thật.", icon="⚠️")
    else:
        st.success("Nguồn: VNDirect dchart API", icon="🟢")
    act = MGR.active()
    if act:
        st.info(f"Đang xử lý: {', '.join(act)}", icon="🧠")
    with st.expander("⚙️ Quản trị dữ liệu"):
        st.caption("Xóa vĩnh viễn TOÀN BỘ lịch sử **và** khóa 'đã dự báo' (làm lại từ đầu). Không hoàn tác.")
        ok = st.checkbox("Tôi hiểu và muốn reset", key="reset_ok")
        if st.button("Reset toàn bộ", disabled=not ok, type="secondary"):
            S.reset_everything()
            st.toast("Đã reset cơ sở dữ liệu", icon="🧹")
            st.rerun()
    st.caption("Chỉ phục vụ học thuật — không phải khuyến nghị đầu tư.")

# ============================================================ hero
st.markdown("""
<div class="hero"><h1>VN30 AI Automatic Forecast</h1>
<p>Dự báo giá đóng cửa phiên kế tiếp của VN-Index &amp; 30 cổ phiếu VN30 bằng Transformer · dữ liệu cập nhật thời gian thực ·
mỗi phiên chỉ dự báo một lần, không thể sửa.</p></div>""", unsafe_allow_html=True)

tab_live, tab_fc, tab_hist, tab_stat, tab_model = st.tabs(
    ["📡 Thị trường", "🔮 Dự báo", "🗂️ Lịch sử dự báo", "📊 Thống kê & Biểu đồ", "🧠 Mô hình"])


# ============================================================ TAB 1 — thời gian thực
def candle_fig(df: pd.DataFrame, live: dict | None, sym: str, fc: dict | None, bars: int):
    d = df.tail(bars).copy()
    if live is not None:
        d = pd.concat([d, pd.DataFrame([live]).set_index("date")[d.columns]])
    sma = d["close"].rolling(20).mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.76, .24], vertical_spacing=.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Giá",
                                 increasing_line_color=UP, decreasing_line_color=DOWN,
                                 increasing_fillcolor=UP, decreasing_fillcolor=DOWN), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=sma, name="SMA20", line=dict(color=ACCENT, width=1.5)), 1, 1)
    colors = [UP if c >= o else DOWN for o, c in zip(d["open"], d["close"])]
    fig.add_trace(go.Bar(x=d.index, y=d["volume"], marker_color=colors, opacity=.55, name="Khối lượng"), 2, 1)
    if live is not None:
        fig.add_trace(go.Scatter(x=[live["date"]], y=[live["close"]], mode="markers", name="Live",
                                 marker=dict(size=11, color=REF, line=dict(width=2, color="white"))), 1, 1)
    if fc:
        fig.add_trace(go.Scatter(x=[pd.Timestamp(fc["target_date"])], y=[fc["predicted"]], mode="markers+text",
                                 name="Dự báo AI", text=["AI"], textposition="top center",
                                 marker=dict(symbol="star", size=16, color=VIOLET, line=dict(width=1, color="white"))), 1, 1)
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, 520)


def live_panel():
    sym = st.session_state.get("sym", C.INDEX)
    # --- đồng bộ: chốt kết quả, phát hiện job xong -> vẽ lại toàn trang
    try:
        settled = settle_pending()
    except Exception:  # noqa: BLE001
        settled = 0
    if MGR.finished != st.session_state.get("_fin_seen", MGR.finished) or settled:
        st.session_state["_fin_seen"] = MGR.finished
        st.rerun()
    st.session_state["_fin_seen"] = MGR.finished

    label, level = D.market_status()
    now = D.now_vn()
    try:
        info = D.get_symbol_data(sym)
    except Exception as e:  # noqa: BLE001
        st.error(f"Không tải được dữ liệu {sym}: {e}. Sẽ tự thử lại ở chu kỳ sau.")
        return
    comp, live = info["completed"], info["live"]
    base_date = comp.index[-1].strftime("%Y-%m-%d")
    fc = S.get_forecast(sym, base_date)
    if st.session_state.get("auto") and not fc and not MGR.job(sym):   # tự động: đúng 1 lần
        MGR.request(sym)

    last_row = comp.iloc[-1]
    price = live["close"] if live else float(last_row["close"])
    ref = float(last_row["close"]) if live else float(comp["close"].iloc[-2])
    chg, pct = price - ref, (price / ref - 1) * 100
    vol = live["volume"] if live else float(last_row["volume"])

    st.markdown(
        f'<span class="pill"><span class="dot {level}"></span>{label}</span> '
        f'<span class="pill">🕒 {now:%H:%M:%S %d/%m/%Y}</span> '
        f'<span class="pill">🔁 cập nhật mỗi {st.session_state.get("refresh", 10)}s</span> '
        f'<span class="pill">Phiên đã chốt: {comp.index[-1]:%d/%m/%Y}</span>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card(f"{sym} · {'Giá live' if live else 'Giá đóng cửa'}", fmt(sym, price),
                     "đang khớp lệnh" if live else f"phiên {comp.index[-1]:%d/%m}", cls(chg)), unsafe_allow_html=True)
    c2.markdown(card("Thay đổi", f"{chg:+,.2f}", f"{pct:+.2f}% so với tham chiếu", cls(chg)), unsafe_allow_html=True)
    c3.markdown(card("Khối lượng", f"{vol:,.0f}", "cổ phiếu" if sym != C.INDEX else "CP toàn sàn"), unsafe_allow_html=True)
    rng = f"{(live or last_row)['low']:,.2f} – {(live or last_row)['high']:,.2f}"
    c4.markdown(card("Biên độ phiên", rng, "thấp – cao"), unsafe_allow_html=True)
    st.write("")

    cL, cR = st.columns([2.1, 1])
    with cL:
        bars = {"3 tháng": 63, "6 tháng": 126, "1 năm": 252, "3 năm": 756}[
            st.radio("Khung", ["3 tháng", "6 tháng", "1 năm", "3 năm"], index=1, horizontal=True,
                     label_visibility="collapsed", key="range")]
        st.plotly_chart(candle_fig(comp, live, sym, fc, bars), use_container_width=True)
    with cR:
        snap = D.market_snapshot()
        ok = snap[snap.get("error").isna()] if "error" in snap else snap
        v30 = ok[ok.symbol != C.INDEX]
        if len(v30):
            secs = sorted(v30["sector"].unique())
            sec_pct = v30.groupby("sector")["pct"].mean()
            tm = go.Figure(go.Treemap(
                ids=secs + list(v30["symbol"]),
                labels=secs + [f"{r.symbol}<br>{r.pct:+.2f}%" for r in v30.itertuples()],
                parents=[""] * len(secs) + list(v30["sector"]),
                values=[0] * len(secs) + [1] * len(v30), branchvalues="remainder",
                marker=dict(colors=list(sec_pct.reindex(secs).clip(-5, 5)) + list(v30["pct"].clip(-5, 5)),
                            colorscale=[[0, DOWN], [.5, "#334155"], [1, UP]], cmid=0, line=dict(width=1, color="#0b1020")),
                textinfo="label", hovertemplate="%{label}<extra></extra>"))
            tm.update_layout(title="Bản đồ nhiệt VN30", margin=dict(l=0, r=0, t=40, b=0), height=520,
                             paper_bgcolor="rgba(0,0,0,0)", template="plotly_dark")
            st.plotly_chart(tm, use_container_width=True)
    with st.expander("📋 Bảng giá toàn rổ", expanded=False):
        t = ok.rename(columns={"symbol": "Mã", "sector": "Ngành", "last": "Giá", "prev": "Tham chiếu",
                               "pct": "%", "volume": "Khối lượng"})[["Mã", "Ngành", "Giá", "Tham chiếu", "%", "Khối lượng"]]
        st.dataframe(t, hide_index=True, use_container_width=True, height=360,
                     column_config={"%": st.column_config.NumberColumn(format="%+.2f%%"),
                                    "Khối lượng": st.column_config.NumberColumn(format="%d")})


with tab_live:
    st.fragment(run_every=st.session_state.get("refresh", 10))(live_panel)()


# ============================================================ TAB 2 — dự báo
def forecast_panel():
    sym = st.session_state.get("sym", C.INDEX)
    try:
        info = D.get_symbol_data(sym)
    except Exception as e:  # noqa: BLE001
        st.error(f"Không tải được dữ liệu {sym}: {e}")
        return
    comp = info["completed"]
    base_date = comp.index[-1].strftime("%Y-%m-%d")
    target = D.next_session(comp.index[-1])
    fc = S.get_forecast(sym, base_date)
    job = MGR.job(sym)
    running = bool(job and job["state"] in ("queued", "running"))
    if MGR.finished != st.session_state.get("_fin_seen_fc", MGR.finished):
        st.session_state["_fin_seen_fc"] = MGR.finished
        st.rerun()
    st.session_state["_fin_seen_fc"] = MGR.finished

    left, right = st.columns([1, 1.8])
    with left:
        if fc:
            delta = (fc["predicted"] / fc["base_close"] - 1) * 100
            tag = "🔒 ĐÃ KHÓA — chỉ dự báo 1 lần"
            clip_note = (f"<div class='note'>⚠ Giá thô {fmt(sym, fc['pred_raw'])} vượt biên độ ±7% nên được kẹp về trần/sàn.</div>"
                         if fc["clipped"] else "")
            arrow = "▲" if delta > 0 else "▼"
            html = (f'<div class="forecast"><span class="lock">{tag}</span>'
                    f'<div class="note" style="margin-top:12px">{sym} · dự báo đóng cửa phiên {pd.Timestamp(fc["target_date"]):%d/%m/%Y}</div>'
                    f'<div class="big {cls(delta)}">{fmt(sym, fc["predicted"])}</div>'
                    f'<div style="font-size:1.1rem" class="{cls(delta)}">{arrow} {delta:+.2f}% so với {fmt(sym, fc["base_close"])}</div>'
                    f'<div class="note" style="margin-top:10px">Tạo lúc {fc["created_at"]} · dữ liệu đến {pd.Timestamp(fc["base_date"]):%d/%m/%Y}</div>'
                    f'{clip_note}</div>')
            st.markdown(html, unsafe_allow_html=True)
            if fc["actual"] is not None:
                err = (fc["actual"] - fc["predicted"]) / fc["actual"] * 100
                st.write("")
                st.markdown(card("Kết quả thực tế", fmt(sym, fc["actual"]),
                                 f"sai số {err:+.2f}% · độ chính xác {100-abs(err):.2f}%"), unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="forecast"><span class="lock">CHƯA DỰ BÁO</span>
              <div class="note" style="margin-top:12px">{sym} · phiên cần dự báo</div>
              <div class="big">{target:%d/%m/%Y}</div>
              <div class="note">Dựa trên 60 phiên đã chốt đến {comp.index[-1]:%d/%m/%Y} (đóng cửa {fmt(sym, float(comp['close'].iloc[-1]))}).
              Sau khi tạo, kết quả bị khóa và không thể dự báo lại.</div></div>""", unsafe_allow_html=True)
            st.write("")
            if running:
                st.info(f"**{job['msg']}** · epoch {job.get('epoch', 0)}"
                        + (f" · loss {job['loss']:.5f}" if job.get("loss") is not None else ""), icon="🧠")
                st.progress(min(job.get("epoch", 0) / max(min(C.MAX_EPOCHS, 120), 1), 0.99))
            elif job and job["state"] == "error":
                st.error(f"Lỗi dự báo: {job['error']}")
            if st.button(f"🔮 Tạo dự báo phiên {target:%d/%m}", type="primary", use_container_width=True, disabled=running):
                r = MGR.request(sym)
                if r.startswith("error"):
                    st.error(r)
                st.rerun()
            st.caption("Nếu đã có phiên mới kể từ lần huấn luyện trước, mô hình sẽ được huấn luyện lại trên dữ liệu đến "
                       f"{comp.index[-1]:%d/%m/%Y} (theo chính sách ở sidebar) rồi mới dự báo — mất vài phút CPU.")

    with right:
        ev = None
        try:
            import json
            p = C.EVAL_DIR / f"{sym}.json"
            ev = json.loads(p.read_text()) if p.exists() else None
        except Exception:  # noqa: BLE001
            pass
        if ev:
            fig = go.Figure()
            x = pd.to_datetime(ev["test_dates"])
            fig.add_trace(go.Scatter(x=x, y=ev["actual"], name="Giá thực", line=dict(color="#60a5fa", width=2.2)))
            fig.add_trace(go.Scatter(x=x, y=ev["pred"], name="Dự báo", line=dict(color=DOWN, width=2, dash="dash")))
            if fc:
                fig.add_trace(go.Scatter(x=[x[-1], pd.Timestamp(fc["target_date"])], y=[ev["actual"][-1], fc["predicted"]],
                                         mode="lines+markers", name="Phiên kế tiếp", line=dict(color=VIOLET, dash="dot"),
                                         marker=dict(size=[0, 14], symbol="star")))
            fig.update_layout(title=f"Giá thực vs dự báo — {C.TEST_DAYS} phiên kiểm định gần nhất")
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)
            a, b, c_, d_ = st.columns(4)
            a.markdown(card("Accuracy", f"{ev['accuracy']:.2f}%", f"ngưỡng bài báo {C.BASELINE:.0f}%",
                            "up" if ev["accuracy"] >= C.BASELINE else "down"), unsafe_allow_html=True)
            b.markdown(card("MAPE", f"{ev['mape']:.2f}%", "sai số tuyệt đối TB"), unsafe_allow_html=True)
            c_.markdown(card("MAE", f"{ev['mae']:.2f}", "đơn vị giá"), unsafe_allow_html=True)
            d_.markdown(card("RMSE", f"{ev['rmse']:.2f}", "đơn vị giá"), unsafe_allow_html=True)
        else:
            st.info("Chưa có kết quả kiểm định cho mã này. Hãy tạo dự báo để mô hình chạy và vẽ biểu đồ so sánh.", icon="ℹ️")


with tab_fc:
    st.fragment(run_every=2 if MGR.active() else None)(forecast_panel)()


# ============================================================ TAB 3 — lịch sử
def prep_history(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["delta"] = (d["predicted"] / d["base_close"] - 1) * 100
    d["actual"] = pd.to_numeric(d["actual"], errors="coerce")
    d["abs_err"] = (d["actual"] - d["predicted"]).abs()
    d["err_pct"] = (d["actual"] - d["predicted"]) / d["actual"] * 100
    d["acc"] = 100 - d["err_pct"].abs()
    same = np.sign(d["predicted"] - d["base_close"]) == np.sign(d["actual"] - d["base_close"])
    d["dir_ok"] = same.astype("object").where(d["actual"].notna(), None)
    d["status"] = np.where(d["actual"].isna(), "⏳ Chờ kết quả", "✅ Đã chốt")
    return d


@st.dialog("Xóa toàn bộ lịch sử?")
def confirm_delete_all(n):
    st.write(f"Bạn sắp xóa **{n}** bản ghi khỏi lịch sử và thống kê.")
    st.caption("Các phiên đã dự báo vẫn được ghi nhớ — hệ thống sẽ không dự báo lại chúng (đảm bảo 1 lần/phiên).")
    c1, c2 = st.columns(2)
    if c1.button("Hủy", use_container_width=True):
        st.rerun()
    if c2.button("Xóa tất cả", type="primary", use_container_width=True):
        S.hide_all()
        st.session_state.pop("hist_sel", None)
        st.rerun()


with tab_hist:
    hist = prep_history(S.list_forecasts())
    if hist.empty:
        st.info("Chưa có dự báo nào. Sang tab **🔮 Dự báo** để tạo dự báo đầu tiên.", icon="🗂️")
    else:
        f1, f2 = st.columns([2, 1])
        pick = f1.multiselect("Lọc theo mã", sorted(hist["symbol"].unique()), placeholder="Tất cả các mã")
        stt = f2.selectbox("Trạng thái", ["Tất cả", "⏳ Chờ kết quả", "✅ Đã chốt"])
        view = hist
        if pick:
            view = view[view["symbol"].isin(pick)]
        if stt != "Tất cả":
            view = view[view["status"] == stt]
        view = view.reset_index(drop=True)
        show = view[["symbol", "base_date", "base_close", "target_date", "predicted", "delta", "actual",
                     "abs_err", "err_pct", "dir_ok", "status", "created_at"]]
        ev = st.dataframe(
            show, hide_index=True, use_container_width=True, height=420, on_select="rerun",
            selection_mode="multi-row", key="hist_sel",
            column_config={
                "symbol": "Mã", "base_date": "Phiên cơ sở", "base_close": st.column_config.NumberColumn("Đóng cửa cơ sở", format="%.2f"),
                "target_date": "Phiên dự báo", "predicted": st.column_config.NumberColumn("Dự báo", format="%.2f"),
                "delta": st.column_config.NumberColumn("Δ% dự báo", format="%+.2f%%"),
                "actual": st.column_config.NumberColumn("Thực tế", format="%.2f"),
                "abs_err": st.column_config.NumberColumn("Sai số", format="%.2f"),
                "err_pct": st.column_config.NumberColumn("Sai số %", format="%+.2f%%"),
                "dir_ok": st.column_config.CheckboxColumn("Đúng xu hướng"),
                "status": "Trạng thái", "created_at": "Tạo lúc"})
        sel = list(ev.selection.rows) if ev and ev.selection else []
        b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.2, 3])
        if b1.button(f"🗑️ Xóa mục chọn ({len(sel)})", disabled=not sel, use_container_width=True):
            n = S.hide(view.loc[sel, "id"].tolist())
            st.toast(f"Đã xóa {n} bản ghi", icon="🗑️")
            st.rerun()
        if b2.button(f"🧹 Xóa {len(view)} dòng đang lọc", disabled=len(view) == len(hist) or not len(view),
                     use_container_width=True):
            S.hide(view["id"].tolist())
            st.rerun()
        if b3.button("💥 Xóa tất cả", use_container_width=True):
            confirm_delete_all(len(hist))
        b4.download_button("⬇️ Xuất CSV", show.to_csv(index=False).encode("utf-8-sig"), "lich_su_du_bao.csv",
                           "text/csv", use_container_width=False)
        st.caption("Chọn dòng bằng ô tick bên trái bảng (nhấn giữ Shift để chọn nhiều). "
                   "Xóa là xóa mềm: phiên đó vẫn bị khóa, không thể dự báo lại.")


# ============================================================ TAB 4 — thống kê
with tab_stat:
    hist = prep_history(S.list_forecasts())
    done = hist[hist["actual"].notna()] if not hist.empty else hist
    total = len(hist)
    k = st.columns(6)
    if len(done):
        mape = done["err_pct"].abs().mean()
        acc = 100 - mape
        rmse = float(np.sqrt(((done["actual"] - done["predicted"]) ** 2).mean()))
        dirs = done["dir_ok"].astype(bool).mean() * 100
        ok_n = int((done["acc"] >= C.BASELINE).sum())
        k[0].markdown(card("Tổng dự báo", f"{total}", f"{len(done)} đã chốt · {total-len(done)} chờ"), unsafe_allow_html=True)
        k[1].markdown(card("Accuracy TB", f"{acc:.2f}%", f"ngưỡng {C.BASELINE:.0f}%", "up" if acc >= C.BASELINE else "down"), unsafe_allow_html=True)
        k[2].markdown(card("MAPE", f"{mape:.2f}%", "sai số % tuyệt đối"), unsafe_allow_html=True)
        k[3].markdown(card("MAE / RMSE", f"{done['abs_err'].mean():.2f}", f"RMSE {rmse:.2f}"), unsafe_allow_html=True)
        k[4].markdown(card("Đúng xu hướng", f"{dirs:.0f}%", "tăng/giảm so với phiên cơ sở", "up" if dirs >= 50 else "down"), unsafe_allow_html=True)
        k[5].markdown(card("Đạt ≥ 93%", f"{ok_n}/{len(done)}", "số dự báo đạt ngưỡng"), unsafe_allow_html=True)
    else:
        k[0].markdown(card("Tổng dự báo", f"{total}", "chưa có kết quả thực tế"), unsafe_allow_html=True)
        st.info("Thống kê thực tế sẽ xuất hiện khi có phiên kế tiếp được chốt (sau 15:05 ngày giao dịch tiếp theo). "
                "Phần **kiểm định 78 phiên** bên dưới dùng được ngay.", icon="📊")
    st.write("")

    if len(done):
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            for s_, g in done.groupby("symbol"):
                fig.add_trace(go.Scatter(x=g["actual"], y=g["predicted"], mode="markers", name=s_,
                                         marker=dict(size=10, opacity=.85)))
            lo = float(min(done["actual"].min(), done["predicted"].min())); hi = float(max(done["actual"].max(), done["predicted"].max()))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Lý tưởng", line=dict(color="#94a3b8", dash="dash")))
            fig.update_layout(title="Dự báo vs Thực tế", xaxis_title="Thực tế", yaxis_title="Dự báo", hovermode="closest")
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        with b:
            fig = go.Figure(go.Histogram(x=done["err_pct"], nbinsx=20, marker_color=ACCENT, opacity=.85))
            fig.add_vline(x=0, line_color="#94a3b8", line_dash="dash")
            fig.update_layout(title="Phân phối sai số (%)", xaxis_title="(Thực tế − Dự báo) / Thực tế · %", yaxis_title="Số lần")
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        c, d = st.columns(2)
        with c:
            g = done.groupby("symbol")["acc"].mean().sort_values(ascending=False)
            fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=[UP if v >= C.BASELINE else DOWN for v in g.values],
                                   text=[f"{v:.1f}" for v in g.values], textposition="outside"))
            fig.add_hline(y=C.BASELINE, line_color="#ef4444", annotation_text="93%")
            fig.update_layout(title="Accuracy thực tế theo mã", yaxis_range=[max(0, g.min() - 4), 101])
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        with d:
            t = done.sort_values("settled_at").reset_index(drop=True)
            t["cum"] = t["acc"].expanding().mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t.index + 1, y=t["acc"], mode="markers", name="Từng dự báo", marker=dict(color=VIOLET, size=8)))
            fig.add_trace(go.Scatter(x=t.index + 1, y=t["cum"], name="Accuracy tích lũy", line=dict(color=ACCENT, width=3)))
            fig.add_hline(y=C.BASELINE, line_color="#ef4444", line_dash="dot")
            fig.update_layout(title="Accuracy tích lũy theo thời gian", xaxis_title="Thứ tự dự báo", yaxis_title="Accuracy %")
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)

    # ---- kiểm định 78 phiên (như Fig. 4 & Fig. 6 của notebook)
    st.markdown("#### 🧪 Kiểm định lịch sử — 78 phiên gần nhất (backtest)")
    import json
    evs = {}
    for p in C.EVAL_DIR.glob("*.json"):
        try:
            evs[p.stem] = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            pass
    if not evs:
        st.caption("Chưa có mã nào được huấn luyện. Hãy chạy dự báo để sinh số liệu kiểm định.")
    else:
        ba = pd.Series({s: e["accuracy"] for s, e in evs.items()}).sort_index()
        e1, e2 = st.columns([2.2, 1])
        with e1:
            fig = go.Figure(go.Bar(x=ba.index, y=ba.values, marker_color=[UP if v >= C.BASELINE else DOWN for v in ba.values],
                                   text=[f"{v:.1f}" for v in ba.values], textposition="outside"))
            fig.add_hline(y=C.BASELINE, line_color="#ef4444", annotation_text="baseline 93%")
            fig.update_layout(title=f"Accuracy từng mã ({len(ba)} mã đã huấn luyện) — = 100 − MAPE",
                              yaxis_range=[max(0, ba.min() - 3), 101])
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)
        with e2:
            sec = pd.Series([C.SECTOR.get(s, "Other") for s in ba.index if s != C.INDEX]).value_counts()
            fig = go.Figure(go.Pie(labels=sec.index, values=sec.values, hole=.55, textinfo="label+percent"))
            fig.update_layout(title="Phân loại theo ngành")
            st.plotly_chart(style_fig(fig, 400).update_layout(showlegend=False), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown(card("Accuracy TB backtest", f"{ba.mean():.2f}%", f"{len(ba)} mã"), unsafe_allow_html=True)
        m2.markdown(card("Mã đạt ≥ 93%", f"{int((ba >= C.BASELINE).sum())}/{len(ba)}", "so với baseline bài báo"), unsafe_allow_html=True)
        m3.markdown(card("Tốt nhất / kém nhất", f"{ba.idxmax()} / {ba.idxmin()}", f"{ba.max():.1f}% / {ba.min():.1f}%"), unsafe_allow_html=True)
        st.write("")
        tbl = pd.DataFrame([{"Mã": s, "Accuracy %": e["accuracy"], "MAPE %": e["mape"], "MAE": e["mae"], "RMSE": e["rmse"],
                             "Epochs": e["epochs"], "Train đến": e["train_end"]} for s, e in sorted(evs.items())])
        st.dataframe(tbl, hide_index=True, use_container_width=True, height=300)


# ============================================================ TAB 5 — mô hình
with tab_model:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("#### Kiến trúc Transformer (theo notebook)")
        st.code("""Input (60 phiên × 9 đặc trưng)
 └─ Dense(64)  →  Positional Embedding
 └─ 4 × [ MultiHeadAttention(4 heads, key_dim=16) → Add&LayerNorm
          Dense(128, ReLU) → Dropout → Dense(64) → Add&LayerNorm ]   (Dropout 0.1)
 └─ GlobalAveragePooling1D → Dropout → Dense(1)
Loss: MSE · Optimizer: Adam · batch 32 · epochs ≤ 1000
EarlyStopping(monitor='loss', patience=8, restore_best_weights=True)""", language="text")
        st.markdown("""
**Đặc trưng (9):** open, high, low, close, volume, SMA20, MACD, MACD-signal, RSI14.
**Chuẩn hóa:** MinMax, fit **chỉ trên tập train** (không rò rỉ dữ liệu).
**Chia dữ liệu:** test = 78 phiên gần nhất; train = toàn bộ lịch sử trước đó.
**Chỉ số:** Accuracy = 100 − MAPE, so với ngưỡng 93% (biên độ sàn HOSE 7%).
""")
    with c2:
        st.markdown("#### Quy tắc vận hành")
        st.markdown(f"""
- **Dữ liệu realtime:** tải lại mỗi {st.session_state.get('refresh', 10)}s; nến hôm nay (trước 15:05) chỉ để hiển thị, **không** đưa vào mô hình.
- **Dự báo 1 lần:** khóa theo cặp *(mã, phiên dữ liệu cuối)* ở cơ sở dữ liệu — không thể ghi đè.
- **Chốt kết quả:** khi phiên kế tiếp đóng cửa, hệ thống tự điền giá thực tế & sai số.
- **Biên độ ±7%:** dự báo cổ phiếu được kẹp trong trần/sàn HOSE (VN-Index không kẹp); giá thô vẫn lưu.
- **Huấn luyện lại:** theo chính sách ở sidebar (mặc định mỗi phiên mới) hoặc bấm tay bên dưới; giữa các lần dùng lại trọng số đã lưu.
""")
        meta = None
        try:
            import json
            mp = C.MODEL_DIR / f"{sym}.meta.json"
            meta = json.loads(mp.read_text()) if mp.exists() else None
        except Exception:  # noqa: BLE001
            pass
        st.markdown(f"#### Mô hình của {sym}")
        if meta:
            st.dataframe(pd.DataFrame({"Thông số": ["Huấn luyện lúc", "Train", "Số phiên train", "Epochs", "Loss cuối"],
                                       "Giá trị": [meta["trained_at"], f"{meta['train_start']} → {meta['train_end']}",
                                                   meta["n_train"], meta["epochs"], f"{meta['final_loss']:.6f}"]}),
                         hide_index=True, use_container_width=True)
            try:
                comp_m = D.get_symbol_data(sym)["completed"]
                stale = max(0, int((comp_m.index > pd.Timestamp(meta["train_end"])).sum()) - C.TEST_DAYS)
                latest = comp_m.index[-1]
                if stale:
                    st.warning(f"Mô hình **chưa học** {stale} phiên mới (phiên mới nhất: {latest:%d/%m/%Y}).", icon="⏳")
                else:
                    st.success(f"Mô hình đã cập nhật đến phiên mới nhất ({latest:%d/%m/%Y}).", icon="✅")
            except Exception:  # noqa: BLE001
                pass
        else:
            st.caption("Chưa huấn luyện mô hình cho mã này.")
        busy = bool(MGR.job(sym) and MGR.job(sym)["state"] in ("queued", "running"))
        if st.button(f"🔁 Huấn luyện lại {sym} trên dữ liệu mới nhất", disabled=busy, type="primary",
                     help="Chỉ cập nhật mô hình & kiểm định 78 phiên. Không tạo hay thay đổi dự báo đã khóa."):
            MGR.retrain(sym)
            st.rerun()
        if busy:
            j = MGR.job(sym)
            st.info(f"{j['msg']} · epoch {j.get('epoch', 0)}", icon="🧠")
        jobs = {s: MGR.job(s) for s in C.SYMBOLS if MGR.job(s)}
        if jobs:
            st.markdown("#### Hàng đợi / tiến trình")
            st.dataframe(pd.DataFrame([{"Mã": s, "Trạng thái": j["state"], "Chi tiết": j["msg"], "Epoch": j.get("epoch", 0)}
                                       for s, j in jobs.items()]), hide_index=True, use_container_width=True)
