# Store Sales – Time Series Forecasting (INT3405)

Bài tập lớn môn Học Máy INT3405: dự báo doanh số 16 ngày cho 1.782 chuỗi (54 cửa hàng × 33 nhóm hàng)
của chuỗi siêu thị Favorita, cuộc thi Kaggle
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).
Metric: RMSLE.

## Notebook

Chạy theo thứ tự (04 dùng kết quả của 02 và 03 trong `outputs/`):

| Notebook | Nội dung |
|---|---|
| `01_eda_baseline.ipynb` | Khám phá dữ liệu, thiết lập validation, baseline trung bình 14 ngày |
| `02_lightgbm_shap.ipynb` | Giải pháp non-DL: LightGBM + giải thích mô hình bằng SHAP (XAI) |
| `03_deep_learning.ipynb` | Giải pháp DL: GRU encoder + MLP dự báo trực tiếp 16 ngày |
| `04_ensemble.ipynb` | Ghép LightGBM + DL trên thang log |

Mỗi notebook ghi `submission.csv` ở thư mục gốc; bản lưu của từng mô hình nằm trong `submissions/`.

## Kết quả

Validation: ngày cắt 30/07/2017, dự đoán 31/07–15/08/2017.

| Mô hình | RMSLE validation | Kaggle public |
|---|---|---|
| Baseline (TB 14 ngày) | 0,519 | – |
| LightGBM | 0,398 | 0,40240 |
| GRU + MLP (DL) | 0,413 | 0,38720 |
| Ghép (w_LGB = 0,75) | 0,3965 | 0,39056 |
| Ghép (w_LGB = 0,32) | – | 0,38256 |

## Chạy lại

1. Tải dữ liệu ở tab Data của cuộc thi, giải nén vào `store-sales-time-series-forecasting/`
   (trên Kaggle Notebook, dữ liệu được nhận tự động ở `/kaggle/input/...`).
2. Cài thư viện:
   ```bash
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
3. Mở các notebook và chạy từ trên xuống. Seed được cố định để kết quả lặp lại được.

## Thư mục

- `figures/`: biểu đồ dùng cho slide báo cáo (EDA, kết quả, SHAP).
- `outputs/`: dự đoán validation/test của từng mô hình, dùng để ghép.
- `submissions/`: các file đã/sẽ nộp lên Kaggle.
