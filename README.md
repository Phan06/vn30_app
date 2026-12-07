# VN30 AI Forecast — Streamlit app (đồ án tốt nghiệp)

Triển khai toàn bộ notebook `Vn_transformer_realtime_fixed.ipynb` thành ứng dụng web.

## Chạy trong Visual Studio Code
1. Cài Python 3.10–3.12, mở thư mục `vn30_app` bằng VS Code (File → Open Folder).
2. Terminal (Ctrl+`):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Trình duyệt mở http://localhost:8501.
   Thử nhanh không cần mạng/huấn luyện lâu (dữ liệu GIẢ LẬP):
   `set VN30_DEMO=1 && set VN30_MAX_EPOCHS=5 && streamlit run app.py` (PowerShell: `$env:VN30_DEMO=1; $env:VN30_MAX_EPOCHS=5`).

## Cấu trúc
| File | Vai trò |
|---|---|
| `app.py` | Giao diện (5 tab: Thị trường · Dự báo · Lịch sử · Thống kê · Mô hình) |
| `data.py` | Lấy dữ liệu VNDirect, làm sạch, nến live, lịch phiên (cell 2 notebook) |
| `features.py` | SMA, MACD, RSI, tạo chuỗi 60 phiên (cell 3, 5) |
| `pipeline.py` | Transformer, huấn luyện, đánh giá 78 phiên, dự báo (cell 4, 5) |
| `service.py` | Hàng đợi dự báo nền, chốt giá thực tế |
| `store.py` | SQLite lịch sử dự báo (`data/forecasts.db`) |
| `config.py` | Siêu tham số & tuỳ chọn |

## Cách đáp ứng các yêu cầu
- **Dữ liệu realtime:** fragment tự chạy lại mỗi 5–60s; lịch sử cache 1h, 20 ngày gần nhất tải lại liên tục và ghép đè. Nến hôm nay (trước 15:05) chỉ hiển thị, không vào mô hình.
- **Dự báo đúng 1 lần/phiên:** khóa `UNIQUE(symbol, base_date)` + `INSERT OR IGNORE` ở SQLite, thêm kiểm tra tồn tại và 1 job/mã. Xóa lịch sử là xóa mềm nên phiên đó không thể dự báo lại. Muốn làm lại từ đầu: sidebar → Quản trị dữ liệu → Reset.
- **Xóa lịch sử:** tick 1 hoặc nhiều dòng → "Xóa mục chọn"; "Xóa N dòng đang lọc"; "Xóa tất cả" (có hộp xác nhận).
- **Thống kê & biểu đồ:** KPI (Accuracy, MAPE, MAE, RMSE, đúng xu hướng, số dự báo ≥ 93%), scatter dự báo–thực tế, phân phối sai số, accuracy theo mã, accuracy tích lũy, backtest 78 phiên (Fig. 6), phân loại ngành (Fig. 4), bản đồ nhiệt VN30.

## Lưu ý
- Lần đầu mỗi mã phải huấn luyện (vài phút CPU); sau đó dùng lại trọng số, huấn luyện lại theo chính sách ở sidebar (mặc định mỗi phiên mới; `RETRAIN_AFTER` trong `config.py`) hoặc bấm "Huấn luyện lại" ở tab Mô hình.
- Ngày lễ: `config.py` chỉ có lễ cố định (1/1, 30/4, 1/5, 2/9). Thêm Tết/Giỗ Tổ vào `EXTRA_HOLIDAYS` để "phiên dự báo" đúng ngày.
- Chỉ phục vụ học thuật, không phải khuyến nghị đầu tư.
