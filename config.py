"""Cấu hình trung tâm — giữ nguyên các siêu tham số của notebook Vn_transformer_realtime_fixed."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = DATA_DIR / "models"
EVAL_DIR = DATA_DIR / "eval"
DB_PATH = DATA_DIR / "forecasts.db"
for _d in (DATA_DIR, MODEL_DIR, EVAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----- Siêu tham số (cell 1 của notebook) -----
SEED = 42
STEP = 60            # 60 phiên liền trước -> dự báo phiên kế tiếp
TEST_DAYS = 78       # 78 phiên gần nhất dùng để kiểm định
EPOCHS = 1000
BATCH_SIZE = 32
PATIENCE = 8
BASELINE = 93.0      # ngưỡng 93% của bài báo
HISTORY_FROM = "2000-01-01"
TZ = "Asia/Ho_Chi_Minh"
MARKET_CLOSE_CLEAN = (15, 5)   # sau 15:05 mới coi phiên hôm nay là hoàn tất

VN30 = ["ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG",
        "MBB","MSN","MWG","PLX","POW","SAB","SHB","SSB","SSI","STB",
        "TCB","TPB","VCB","VHM","VIB","VIC","VJC","VNM","VPB","VRE"]
INDEX = "VNINDEX"
SYMBOLS = [INDEX] + VN30
SECTOR = {"ACB":"Finance","BCM":"Build","BID":"Finance","BVH":"Finance","CTG":"Finance","FPT":"Technology",
          "GAS":"Utilities","GVR":"Manufacturing","HDB":"Finance","HPG":"Manufacturing","MBB":"Finance",
          "MSN":"Manufacturing","MWG":"Retail","PLX":"Oil and Gas","POW":"Utilities","SAB":"Manufacturing",
          "SHB":"Finance","SSB":"Finance","SSI":"Finance","STB":"Finance","TCB":"Finance","TPB":"Finance",
          "VCB":"Finance","VHM":"Build","VIB":"Finance","VIC":"Build","VJC":"Carriage","VNM":"Manufacturing",
          "VPB":"Finance","VRE":"Build", INDEX: "Index"}

# ----- Tham số riêng của ứng dụng -----
PRICE_LIMIT = 0.07        # biên độ sàn HOSE ±7%: dự báo cổ phiếu được kẹp trong biên này
RETRAIN_AFTER = 1         # mặc định: huấn luyện lại mỗi khi có >= 1 phiên mới (0 = chỉ khi bấm tay). Chỉnh ở sidebar
RECENT_DAYS = 20          # cửa sổ tải "nhẹ" để cập nhật liên tục
RECENT_TTL = 8            # giây — cache dữ liệu gần đây (thời gian thực)
FULL_TTL = 3600           # giây — cache toàn bộ lịch sử

# Ngày nghỉ lễ cố định hằng năm (MM-DD). Tết/Giỗ Tổ thay đổi theo năm -> thêm vào EXTRA_HOLIDAYS.
FIXED_HOLIDAYS = {"01-01", "04-30", "05-01", "09-02"}
EXTRA_HOLIDAYS = {  # YYYY-MM-DD — chỉnh theo thông báo của HOSE
}

# ----- Chế độ demo / thử nghiệm ngoại tuyến -----
DEMO = os.getenv("VN30_DEMO", "0") == "1"                # dữ liệu giả lập (KHÔNG dùng khi bảo vệ trừ khi nói rõ)
MAX_EPOCHS = int(os.getenv("VN30_MAX_EPOCHS", EPOCHS))  # hạ để chạy thử nhanh
