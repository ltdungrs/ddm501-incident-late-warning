# Nhật ký chạy (RUN_LOG)

Giờ địa phương là UTC+7, ngày 29/12/2026. Giờ từng lần chạy (UTC) nằm trong mỗi file JSON ở `raw/`.

## Máy và môi trường

- Máy Lenovo Legion Y545 (Lenovo 81Q6, i7-9750H, 32 GB, Windows 11), cắm điện, chỉ dùng CPU, 6 luồng.
- Python 3.11.9 trong `.venv`; phiên bản thư viện đúng `requirements.txt` (`raw/pip_freeze.txt`, `raw/env.json`).
- Không dùng Docker, không dùng Colab, không cài gì ở mức hệ thống, không phát sinh chi phí.

## Lệnh và giờ thật

| Bước | Lệnh (từ `02_experiments/`) | Giờ địa phương | Thời lượng |
|---|---|---|---|
| Kiểm thử đơn vị | `python scripts/test_common.py` | 00:25 | vài giây |
| Pre-flight | `python scripts/00_setup.py` | 00:18-00:19 | khoảng 25 giây; 24/24 đạt |
| Smoke | bốn script với `--smoke_test` | 00:25-00:28 | 88 giây |
| Khối R | `python scripts/30_reference.py` | 00:28 | 16 giây |
| Khối F, lần 1 (dừng) | `python scripts/10_fatimah.py` | 00:28-00:39 | khoảng 11 phút |
| Khối F, lần 2 (chạy tiếp) | `python scripts/10_fatimah.py` | 00:39-00:42 | 168 giây |
| Khối S | `python scripts/20_sinkron.py` | 00:43-00:46 | 194 giây |
| Gom kết quả lõi | `python scripts/50_collect.py` | 00:48-00:51 | 168 giây |
| Smoke khối M | `python scripts/40_mishra.py --smoke_test` | 00:53 | 20 giây |
| Khối M | `python scripts/40_mishra.py` | 00:53-00:56 | 182 giây |
| Gom lại có khối M, rồi sửa hình và bảng | `python scripts/50_collect.py` | từ 00:56 | khoảng 200 giây mỗi lượt |

Lõi (R, F, S, gom) xong lúc 00:51, tức khoảng 23 phút kể từ khi khối R bắt đầu, dưới trần 60 phút. Ước lượng từ
smoke test nằm trong trần nên không cắt gì (`raw/env.json`, ghi trước khi có điểm số).

Tập kiểm của khối R được chấm đúng một lần (lúc 00:28). `raw/R_selection.json` được ghi trước đó, gồm kết quả L1,
L4-L9, L10a, L11.

## Sự cố

1. Tải UCI bằng `urllib` lỗi "certificate has expired" từ kho chứng chỉ mà Python dùng trên máy này. Thêm đường lùi
   dùng `curl`, vẫn bật kiểm chứng chỉ; mã băm CSV khớp mục A của protocol.
2. `00_setup.py` dừng một lần vì lỗi trùng tên chỉ mục của pandas trong `populations.py`, trước khi huấn luyện gì. Đã
   sửa rồi chạy lại toàn bộ pre-flight.
3. Khối F lần 1: cách chia theo sự cố so khớp mã sự cố dạng chuỗi nên gần như đứng yên. Tôi dừng tiến trình do chính
   mình chạy, đổi sang mã số nguyên (cùng tập thành viên, cùng cách chia), rồi chạy tiếp. Các lần A1, A2, A3, C0 đã lưu
   trước đó không đi qua đoạn mã này và được giữ nguyên. Log lần 1: `raw/10_fatimah_attempt1_stopped.log`.
4. Một ca kiểm thử đơn vị do tôi viết sai kỳ vọng (luật phán quyết), đã sửa trước khi chạy.
5. Xoá dòng thông báo của pip có chứa đường dẫn máy khỏi `raw/pip_install.log`.
6. Đã xoá file kết quả của smoke test (`raw/smoke/`), vì nhãn của chúng đã xáo trộn nên điểm không có nghĩa; giữ log
   `raw/smoke_*.log`.

## Chỗ lệch so với protocol

1. Script đặt ở `02_experiments/scripts/` (protocol ghi ngay trong `02_experiments/`); đầu ra gom đặt ở `03_derived/`
   (protocol ghi `derived/`).
2. Công cụ tải: thêm `curl` làm đường lùi (sự cố 1).
3. Smoke test chạy trên nhãn đã xáo trộn để không sinh ra điểm thật nào.
4. Sửa sau khi đã có kết quả, không đổi phép tính hay số nào đã chấm: `50_collect.py` và `report_outputs.py` (bố cục
   hình, độ rộng bảng, thêm mã số trong `metrics.json`, khoảng tin cậy AUC của G5); `00_setup.py` (kiểm nguồn điện chấp
   nhận "không biết" trên hệ không phải Windows).
5. Ngoài PNG, hình được xuất thêm PDF.

## Lựa chọn khi cài đặt mà protocol không nêu

Ngưỡng và dự đoán:

- Ngưỡng 0,5 nghĩa là p > 0,5; ngưỡng chọn trên validation dùng p >= t; MCC bằng nhau thì lấy ngưỡng cao hơn.
- Khối R xếp hạng theo xác suất sau Platt. Platt của scikit-learn khớp trên `decision_function` với hồi quy logistic và
  trên `predict_proba` với LightGBM.

Khối F:

- Tập giữ lại trong Optuna (20% train, theo dòng) dùng hạt 42.
- Validation của G1-G3: 20% sự cố của train, phân tầng theo nhãn sự cố, cùng hạt với cách chia.
- Validation của G4: 20% sự cố mở muộn nhất; phần học mở sớm hơn đầu validation hơn 72 giờ.
- Từ G1 và ở B6, bộ mã hoá chỉ học trên các dòng mô hình học (không gồm validation).
- L10b: hạt xáo nhãn trùng hạt chia (42, 7, 13, 21, 99).

Kiểm rò rỉ:

- L2 và L3 so giá trị thô của các đặc trưng được dùng.
- L4/L5: nhãn `sla_met` coi là biết tại max(closed_at, resolved_at); nhãn 72 giờ biết tại opened_at + 72 giờ (L4) hoặc
  min(resolved_at, opened_at + 72 giờ) (L5). Giờ dự đoán của một dòng là `sys_updated_at`; khối S dùng `opened_at`.
- L9 ở giai đoạn A đo trên test.

Khối R:

- Hồi quy logistic: `max_iter=1000`; one-hot cho 9 cột chữ, chuẩn hoá 5 cột số (giờ mở và thứ trong tuần là số).
- LightGBM không đặt `force_col_wise`; kiểm tất định bằng cách học lại và so trên validation.

Khối S, U3: train gồm mọi phiếu trong quần thể mở trước 01/5 (kể cả ngày 29/2) và giải quyết trước 01/5.

Khối M:

- "Một dòng mỗi build" lấy dòng đầu trong file.
- File không có giờ đầy đủ nên L4 dùng `tr_build_id` làm thứ tự thời gian.
- Cột loại 2: danh sách trong file phân loại của gói cộng tám cột trong protocol; `test_coverage_delta` không có trong
  CSV. Cột hằng bị bỏ như mã công bố.
- L10b chỉ dùng Random Forest.
- L3 coi là cột giờ/đếm: các cột thời điểm, tuổi dự án và các cột đếm (danh sách `TIME_AND_COUNT` trong
  `scripts/40_mishra.py`).

Khoảng tin cậy: hai lần chạy cùng dòng test thì bootstrap theo cặp (seed 2026); khác dòng test thì lấy mẫu độc lập
(2026 và 2027); bootstrap theo ngày dùng seed 2028.

## Sửa sau vòng rà soát kết quả

Không huấn luyện lại, không chấm lại TEST: mọi số mới được tính từ
file đã lưu trong `raw/`, bằng `50_collect.py` (log: `raw/50_collect_round2.log`; `raw/50_collect.log` giữ của vòng 1).

- Thêm Precision@50 và recall@50 cho sáu cấu hình khối R, từ xác suất TEST đã lưu (cùng seed bootstrap).
- Thêm mốc "đoán tất cả là trễ" (từ `R_results.json`) và đường học S-A3 (từ `S_A3-s42.json`) vào `../03_derived/`.
- Nêu phạm vi của R1 ở Hình 4, `tab_06`, `table_reference.csv` và `metrics.json`.
- Hình 2: nhãn G1 thành B1+B4+B6, thêm chú thích. `tab_02`: thêm cột lớp ít và tỉ lệ ở test.
- Nêu giới hạn 1.556 sự cố thiếu `resolved_at`; số này tính bằng 24.918 (`preflight.json`) trừ số sự cố của F-B1.
- Hình 1, 2: dời nhãn số; Hình 4: đường mục tiêu 75% vẽ thành dải xám để không bị đường 75,2% che; `tab_05` thêm cột
  accuracy, P@50, R@50 ("không áp dụng" ở khối F); bảng không còn in "-0,000".
- Các mã đã có trong `metrics.json` của vòng 1 giữ nguyên giá trị và khoảng tin cậy; chỉ thêm mã mới.

## Protocol đã dùng

SHA256 của file đã khoá trước khi chạy: `f4c19225a852b381029e0f378d3ca40239092e151880370fe87390bf0f182a5e`. Bản trong kho công khai khác ở vài
chỗ nêu tên nội bộ; xem `../PACKAGE_NOTES.md`.
