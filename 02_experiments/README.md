# Thí nghiệm: tái lập các nghiên cứu trên nhật ký sự cố và thiết lập của bài tập

Kế hoạch đã khoá trước khi chạy: `protocol_lock.md` (mã băm trong `PROTOCOL_SHA256.txt`). Mọi lựa chọn, biến thể,
ngưỡng và luật phán quyết nằm trong đó. Chỗ lệch khi chạy ghi ở `RUN_LOG.md`.

## Các khối

| Khối | Nội dung | Script |
|---|---|---|
| F | Fatimah, Tania, Meiriza 2025 (JOISIE 9(1), DOI 10.35145/joisie.v9i1.4943), dữ liệu UCI 498 | `scripts/10_fatimah.py` |
| S | Caturkusuma và cộng sự 2025 (Sinkron 9(1), DOI 10.33395/sinkron.v9i1.14310), dữ liệu UCI 498 | `scripts/20_sinkron.py` |
| R | Thiết lập của bài tập: xếp hạng phiếu có nguy cơ trễ tại giờ mở + 4 | `scripts/30_reference.py` |
| M | Mishra và cộng sự 2026 (PLoS ONE, DOI 10.1371/journal.pone.0340167), từ gói công bố trên Zenodo | `scripts/40_mishra.py` |

Các kết quả không khớp số đã in không nói rằng bài gốc sai: chúng có thể đến từ phần bài không nêu, từ phiên bản thư
viện, hoặc từ cách chúng tôi dựng lại.

## Dữ liệu (không nằm trong git, `00_setup.py` tự tải và kiểm SHA256)

- UCI 498, Incident management process enriched event log, CC BY 4.0, DOI 10.24432/C57S4H.
- Gói của Mishra và cộng sự: Zenodo record 17745286 (giấy phép MIT của gói). Script chỉ đọc file CSV; không chạy mã
  trong gói.

Địa chỉ tải, kích thước và mã băm của lần chạy này nằm trong `raw/env.json`.

## Chạy lại từ bản clone sạch

Cần Python 3.11.9 và khoảng 2 GB đĩa trống. Chạy từ thư mục `02_experiments/`. Trên Linux và macOS thay
`.venv/Scripts/python` bằng `.venv/bin/python` (lần chạy gốc dùng Windows 11; hệ khác chưa thử).

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/test_common.py
.venv/Scripts/python scripts/00_setup.py          # tải dữ liệu, kiểm mọi số đếm; lệch thì dừng
```

Kết quả đã có nằm trong `raw/`. Các script bỏ qua cấu hình đã có file kết quả, và `30_reference.py` từ chối chấm tập
kiểm lần thứ hai. Muốn chạy lại từ đầu thì chuyển `raw/` sang chỗ khác trước:

```
mv raw raw_original && mkdir raw
.venv/Scripts/python scripts/00_setup.py
.venv/Scripts/python scripts/30_reference.py
.venv/Scripts/python scripts/10_fatimah.py
.venv/Scripts/python scripts/20_sinkron.py
.venv/Scripts/python scripts/50_collect.py
.venv/Scripts/python scripts/40_mishra.py         # tuỳ chọn
.venv/Scripts/python scripts/50_collect.py
```

`--smoke_test` chạy mỗi script trên 10% sự cố với nhãn đã xáo trộn, chỉ để thử đường chạy và đo giờ; điểm sinh ra
không có nghĩa.

## Đầu ra

- `raw/`: khối F, S, M mỗi lần chạy một file JSON (cấu hình, số đếm, chỉ số, kết quả kiểm L1-L14, máy và phiên bản) và
  một file dự đoán từng dòng nén gzip (riêng đường học S-A3 chỉ có JSON); khối R có `R_selection.json`, `R_results.json`
  và `R_test_pred.csv.gz`; `preflight.json`, `env.json`, log của từng script; `SHA256SUMS`.
- `../03_derived/`: `metrics.json` (mỗi số một mã, kèm công thức, tử số, mẫu số, file nguồn), bảng CSV và LaTeX, hình
  PDF và PNG, `checks.csv`. Tất cả do `scripts/50_collect.py` sinh ra; không sửa tay.

Giới hạn khi đọc số: B5, G3, G4 và S-T3 tính trên quần thể đã loại 1.556 sự cố thiếu `resolved_at`, nên tỉ lệ trễ
(đích trung bình) cao hơn thực tế. R1 là thứ tự của luật hiện tại áp trên phiếu mới tới mốc 4 giờ, không phải phép đo
quy trình hiện tại.

Bảng LaTeX cần gói `booktabs` và `graphicx`.

Kiểm mã băm: `cd raw && sha256sum -c SHA256SUMS`, và tương tự trong `../03_derived/`.

Các file kết quả được ghi nguyên byte (`.gitattributes` đặt `* -text`) để mã băm giữ đúng sau khi clone.
