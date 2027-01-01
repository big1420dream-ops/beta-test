# NHTM NIM Research Explorer

Ứng dụng web tương tác **Streamlit** phân tích kinh tế lượng dữ liệu bảng (Panel Data) về biên lãi ròng (**NIM**) của các Ngân hàng Thương mại Việt Nam (NHTM). Mã nguồn tái lập đầy đủ logic kiểm toán, kỹ nghệ đặc trưng và mô hình `PanelOLS` từ notebook nghiên cứu gốc, thiết kế theo triết lý tối giản hiện đại (Apple HIG / Impeccable), sẵn sàng deploy trực tiếp lên **Streamlit Community Cloud**.

---

## Demo giao diện

| T1 · GAP & Cấu trúc Tiền gửi | T2 · Retail vs Corporate |
| :---: | :---: |
| ![T1 GAP](exports/demo_images/01_t1_gap_deposits.png) | ![T2 Segments](exports/demo_images/02_t2_retail_corporate.png) |

| T3 · Rủi ro Nợ xấu (NPL) | T4 · Quy mô & Chi phí hoạt động |
| :---: | :---: |
| ![T3 NPL](exports/demo_images/03_t3_npl_audit.png) | ![T4 Size Opex](exports/demo_images/04_t4_size_opex.png) |

---

## Tính năng chính

- **Nạp dữ liệu động:** Tự động đọc `Data_NHTM_Audited_Clean.xlsx` (sheet `Cleaned_Panel` và `Data_Audit_Log` nếu có), đồng thời hỗ trợ **upload tệp `.xlsx`/`.csv` mới** từ thanh bên trái.
- **4 chủ đề nghiên cứu tương tác (Interactive Research Explorer):**
  1. **T1 · GAP & Tiền gửi:** Ước lượng song song 3 đặc tả `PanelOLS` (Entity FE Robust, Driscoll-Kraay Bartlett kernel, Two-Way FE), biểu đồ tác động biên `∂NIM/∂GAP`, bộ mô phỏng kịch bản bps (`Scenario Lab`) và xuất `JSON`/`CSV`.
  2. **T2 · Retail vs Corporate:** Tái lập chỉ số định hướng bán lẻ `ROI` và so sánh 3 mô hình `Overall / Retail / Corporate` (kèm nhãn cảnh báo `PROXY` minh bạch).
  3. **T3 · Rủi ro Nợ xấu (NPL):** Kiểm toán độ phủ dữ liệu, phát hiện chuỗi hằng số do `ffill/bfill`, tự động chạy hồi quy NPL khi tệp tải lên có cột `NPL`.
  4. **T4 · Quy mô & Chi phí:** Hiệu quả `Opex/Assets` vs `NIM`, ma trận tương quan Pearson, kiểm định đa cộng tuyến `VIF`, kiểm định `Hausman (FE vs RE)` và xu hướng trung bình ngành.
- **Cấu trúc 4 khu vực chuẩn học thuật** cho mọi chủ đề: *(01) Kết quả & Biểu đồ tương tác*, *(02) Pipeline & Cơ sở lý thuyết + trích dẫn DOI đã xác minh*, *(03) Hạn chế & Cảnh báo kiểm toán*, *(04) Lợi thế & Hướng nâng cấp*.

---

## Cấu trúc thư mục

```text
.
├── app.py                        # Ứng dụng Streamlit hoàn chỉnh (tệp deploy chính)
├── requirements.txt              # Thư viện Python tương thích Streamlit Cloud
├── README.md                     # Tài liệu hướng dẫn này
├── .streamlit/config.toml        # Khóa theme sáng Apple Blue (#0066CC) đồng nhất
├── Data_NHTM_Audited_Clean.xlsx  # Bộ dữ liệu mặc định (11 NHTM, 2011–2023)
├── scripts/
│   └── capture_demo.py           # Script Playwright headless chụp ảnh demo (không cần khi deploy)
└── exports/
    └── demo_images/              # Ảnh chụp màn hình 1440×900 (2x scale)
```

---

## Cài đặt & Chạy Local

Yêu cầu Python **3.10–3.12**.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Ứng dụng mặc định mở tại `http://localhost:8501`.

---

## Deploy lên Streamlit Community Cloud qua GitHub

1. Đẩy các tệp sau lên repository GitHub công khai hoặc riêng tư:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `Data_NHTM_Audited_Clean.xlsx` *(khuyến nghị thay bằng tệp dữ liệu thực đầy đủ 2 sheet `Cleaned_Panel` và `Data_Audit_Log` trước khi công bố)*
2. Truy cập [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Chọn đúng repository, branch (`main`), và Main file path: `app.py`.
4. Nhấn **Deploy**.

> **Lưu ý:** Không thêm `playwright` vào `requirements.txt` để giữ môi trường Streamlit Cloud gọn nhẹ và build nhanh.

---

## Chụp ảnh demo tự động (tùy chọn, local)

```bash
pip install playwright
playwright install chromium  # bỏ qua nếu dùng Microsoft Edge có sẵn trên Windows
python scripts/capture_demo.py
```

Ảnh độ phân giải cao (`1440×900`, `device_scale_factor=2`) được lưu tại `exports/demo_images/`.

---

## Lưu ý Kiểm toán Dữ liệu (Quan trọng)

Ứng dụng tích hợp lớp `BankDataAuditor` chạy kiểm toán **trực tiếp** mỗi khi nạp tệp mới:

- **Tệp mặc định trong workspace (`Data_NHTM_Audited_Clean.xlsx`):** Hiện chỉ gồm **1 sheet (`Cleaned_Panel`)** với 143 dòng (11 NHTM, 2011–2023) và **không có sheet `Data_Audit_Log`**. Phân phối NIM khớp với khối dữ liệu giả lập fallback (`np.random.uniform(0.015, 0.045)`) trong **Cell 25** của notebook gốc — ứng dụng sẽ tự động gắn cờ **CRITICAL** nhắc người dùng chỉ dùng cho mục đích demo kỹ thuật.
- **Ràng buộc kế toán dương:** Tự động loại bỏ mọi quan sát có `Loans ≤ 0`, `Total_Assets ≤ 0`, hoặc `Deposits ≤ 0` (chặn lỗi tương tự `OCB 2023 Loans=0` trong bản dữ liệu cũ).
- **Không nội suy thô (`ffill/bfill`):** Ngăn ngừa biến thiên giả trên chuỗi `NPL` khuyết thiếu nhiều (119/143 dòng trong bản gốc) và tự động gắn cờ nếu phát hiện ngân hàng có giá trị hằng số.
- **Biến thay thế (Proxy):**
  - `Deposit_to_Assets_Ratio` chưa phải `CASA` thực (thiếu tách tiền gửi không kỳ hạn).
  - Phân khúc `Retail` / `Corporate` ở Tab T2 là biến tổng hợp từ chỉ số `ROI`.
- **Số cụm nhỏ (`N = 11 < 30`):** Sai số chuẩn gộp cụm có thể bị thiên lệch giảm (Cameron & Miller, 2015); luôn đọc đối chiếu cùng **Model B (Driscoll-Kraay kernel Bartlett)**.
