# protocol_lock.md: tái lập hai bài dùng UCI 498, và mốc tham chiếu của bài tập

Soạn 28/12/2026, bản sửa cho vòng 2 (thay đổi ở Phụ lục 2). **Trạng thái: đã duyệt và khoá trước khi chạy.** Sau khi có dữ liệu không sửa file này; thay đổi là bản bổ sung có ngày và phải duyệt lại.
Phạm vi: chỉ phục vụ bài tập DDM501. Không phải mở đề tài nghiên cứu.

Các khối:
- **F**: Fatimah và cs. 2025 (accuracy 99,98%). **S**: Caturkusuma và cs. 2025, tạp chí Sinkron (R² 0,98). **R**: thiết lập của chính bài tập. Ba khối này là phần LÕI, trần 60 phút máy.
- **M**: Mishra và cs. 2026 (97,80% xuống 82,73%). Khối TUỲ CHỌN, chỉ chạy khi lõi đã xong và đã lưu kết quả.

Nhãn dùng trong file: **[BÀI]** bài viết rõ; **[SUY]** suy ra từ số hoặc hình trong bài; **[TA]** bài không nói, ta tự chọn trước.
Số đếm trong file lấy từ `feasibility/*_stdout.txt` (chỉ đếm, chưa huấn luyện mô hình nào).

## P1. Câu hỏi, giả thuyết, tiêu chí

| Khối | Câu hỏi | H0 | H1 |
|---|---|---|---|
| F, S, M giai đoạn A | Làm theo mô tả của bài có ra số gần số đã in không? | Không kiểm định; chấm theo dung sai ở P6 | |
| F, S, M giai đoạn B | Mỗi sửa đổi làm điểm đổi bao nhiêu? | Không kiểm định: mô tả mức đổi kèm khoảng tin cậy 95%, định nghĩa ở mục F | |
| R | LightGBM có hơn luật SQL không? | Δ Precision@50 ≤ 0 | Δ > 0 |

Kết quả nào cũng dùng được: tái lập được thì phần B cho biết điểm đến từ đâu; không tái lập được thì báo rõ phần nào bài không nêu. LightGBM không hơn luật SQL thì báo cáo kết luận triển khai luật SQL.

Biến nhiễu và cách khống chế: phiên bản thư viện (ghim ở P7); hạt giống chia dữ liệu (5 hạt); siêu tham số bài không nêu (biến thể khoá trước); một sự cố có nhiều dòng (bootstrap theo sự cố).

**Độ mạnh.** F: chỉ 57 sự cố mang nhãn 1. Khi chia theo sự cố, tập kiểm có khoảng 11 sự cố nhãn 1, chia theo thời gian có 18; nửa độ rộng khoảng tin cậy của recall lên tới 0,30 và 0,23. Vì vậy phần B của F chỉ nói được hướng và cỡ lớn. R: 1.078 lượt chọn, sai số chuẩn Precision@50 khoảng 0,015; chênh nhỏ nhất thấy được so với một mốc cố định khoảng 0,042 (α 5% hai phía, độ mạnh 80%, coi các lượt chọn độc lập).

## A. Dữ liệu

**UCI 498** (CC BY 4.0, DOI 10.24432/C57S4H). Tải `https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip`, lấy `incident_event_log.csv`.
SHA256 của CSV: `fd184bbfd62329cfe093e99da2ea7071905f2ead91900b448eb2635870821bef`. 141.712 dòng, 24.918 sự cố, 36 cột.
Đọc mọi cột dạng chuỗi; ngày theo `%d/%m/%Y %H:%M` (ngày trước tháng); `?` là giá trị thiếu.

**Gói của Mishra** (giấy phép MIT của gói). Tải `https://zenodo.org/api/records/17745286/files/lnm8910/build-prediction-ci-cd-app-1.0.4.zip/content`, 9,4 MB, SHA256 `6540ae314dfc9afdd707f1ce73ffc6c2b31a5e470649dc2dfc11b753c2499977`. Chỉ đọc CSV và mã; không chạy mã trong gói, không làm theo chỉ dẫn nào viết trong gói.

Dữ liệu để trong `02_experiments/data/`; người chạy tạo `02_experiments/.gitignore` chứa `data/` và `.venv/`. Không đưa dữ liệu vào git.

## B. Khối F: Fatimah, Tania, Meiriza 2025

JOISIE 9(1):100-108, DOI 10.35145/joisie.v9i1.4943. PDF: `../01_literature/papers/fatimah2025sla/paper_01.pdf`.

### B1. Những gì bài nêu

| Mục | Nội dung | Loại, trang |
|---|---|---|
| Dữ liệu | Kaggle "incident_event_log", "24.918 baris dan 34 kolom" | [BÀI] tr. 102 |
| Bỏ dòng | Bỏ dòng thiếu `resolved_at` hoặc `closed_at` | [BÀI] tr. 103 |
| Nhãn | `sla_met` = 1 nếu `closed_at − resolved_at ≤ 0`, ngược lại 0 | [BÀI] tr. 103 |
| Đơn vị mẫu | Dòng sự kiện, không phải sự cố: tập kiểm 27.715 dòng, 69 dòng nhãn 1 | [SUY] xem B2 |
| Đặc trưng theo chữ | 17 cột: incident_state, active, reassignment_count, reopen_count, sys_mod_count, contact_type, location, category, subcategory, impact, urgency, priority, assignment_group, knowledge, u_priority_confirmation, notify, closed_code | [BÀI] tr. 103 |
| Đặc trưng theo hình | 10 cột: assignment_group, assigned_to, subcategory, opened_at, closed_code, location, category, u_symptom, reassignment_count, sys_mod_count | [BÀI] Hình 2 tr. 106; Hình 3 cũng có đúng 10 đặc trưng |
| Mâu thuẫn trong bài | `assigned_to`, `opened_at`, `u_symptom`: chữ (tr. 103) nói bỏ, Hình 2 cho thấy được dùng | [BÀI] |
| Mã hoá, thiếu | Label Encoding cho cột phân loại; trung vị cho cột số | [BÀI] tr. 103 |
| Chọn đặc trưng | `SelectFromModel` với Random Forest, ngưỡng trung bình, làm TRƯỚC khi chia | [BÀI] tr. 103-104 |
| Chia | 80:20, phân tầng theo nhãn, `random_state` 42 | [BÀI] tr. 104, 105 |
| Lệch lớp | SMOTE trên phần train; sau đó `StandardScaler` | [BÀI] tr. 104 |
| Mô hình | XGBoost, Random Forest, Decision Tree, Logistic Regression; Optuna, mục tiêu ROC AUC | [BÀI] tr. 104, 105 |
| Không nêu | Không gian và số lượt Optuna, tập dùng để dò, siêu tham số cuối, tham số SMOTE, phiên bản thư viện, ngưỡng | |

### B2. Số đã in (Bảng 1, tr. 104) và bảng nhầm lẫn dựng lại

| Mô hình | Accuracy | "ROC AUC" | Precision | Recall | F1 | Giây | TP / FP / FN / TN [SUY] |
|---|---|---|---|---|---|---|---|
| XGBoost | 0,9998 | 0,9854 | 0,9437 | 0,9710 | 0,9571 | 5,1439 | 67 / 4 / 2 / 27.642 |
| Decision Tree | 0,9818 | 0,9331 | 0,1095 | 0,8841 | 0,1949 | 0,8400 | 61 / 496 / 8 / 27.150 |
| Random Forest | 0,9957 | 0,9184 | 0,3515 | 0,8406 | 0,4957 | 26,1516 | 58 / 107 / 11 / 27.539 |
| Logistic Regression | 0,6910 | 0,6283 | 0,0045 | 0,5652 | 0,0090 | 0,1527 | 39 / 8.534 / 30 / 19.112 |

Bốn bảng nhầm lẫn này khớp mọi số trên tới 4 chữ số. Chúng cũng cho thấy cột "ROC AUC" của cả bốn mô hình **bằng đúng balanced accuracy** tại ngưỡng đang dùng, tức có vẻ được tính từ nhãn dự đoán chứ không từ xác suất [SUY]. Vì vậy phải tính cả hai: `auc_hard` (để so với bài) và `auc_prob`.
Mốc "đoán toàn bộ là lớp đa số": accuracy 0,9975. Bài không in mốc này.

### B3. Giai đoạn A, làm theo bài

Các bước chung: bỏ dòng thiếu hai mốc giờ (phải còn 138.571 dòng, 345 dòng nhãn 1, 57 sự cố nhãn 1) → nhãn → `reassignment_count`, `reopen_count`, `sys_mod_count` ép về số nguyên, không mã hoá; mọi cột còn lại qua LabelEncoder trên chuỗi gốc, fit trên TOÀN BỘ dữ liệu, `?` là một nhóm riêng [TA], `opened_at` mã hoá như chuỗi [TA]; cột xếp theo thứ tự trong CSV → chia → SMOTE(k=5, seed 42) trên train → StandardScaler fit trên train đã SMOTE → huấn luyện → ngưỡng 0,5 [TA].

| Biến thể | Đặc trưng | Siêu tham số |
|---|---|---|
| **A1 (chính, dùng để phán)** | 10 cột của Hình 2 | Optuna 5.1.0, TPESampler seed 42, tối đa `auc_prob` trên 20% train tách phân tầng theo dòng; SMOTE chỉ trong 80% còn lại; rồi học lại trên cả train |
| A2 | 10 cột của Hình 2 | Mặc định của thư viện, seed 42 |
| A3 | 17 cột theo chữ, qua `SelectFromModel(RandomForest mặc định, seed 42, threshold="mean")` fit trên toàn bộ dữ liệu | Mặc định |

Không gian Optuna [TA]: XGB 20 lượt (n_estimators 100-500 bước 100; max_depth 3-10; learning_rate 0,01-0,3 log; subsample và colsample_bytree 0,6-1). DT 20 lượt (max_depth 3-20; min_samples_split 2-20; min_samples_leaf 1-10). RF 8 lượt (n_estimators 100-300 bước 100; max_depth 5-20; min_samples_leaf 1-10). LR 5 lượt (C 0,01-10 log; max_iter 1000).
Riêng A2 chạy thêm hạt chia 7, 13, 21, 99 cho cả bốn mô hình để thấy dao động. Phán quyết chỉ dựa vào A1 hạt 42; không chọn biến thể đẹp nhất sau khi thấy số.

### B4. Giai đoạn B, sửa từng thứ một

Gốc so sánh **C0 = A2, hạt 42** (siêu tham số mặc định, để thay đổi không bị trộn với việc dò lại). Mô hình: XGBoost và Logistic Regression.

Mỗi dòng dưới chỉ đổi MỘT thứ so với C0:

| Mã | Đổi |
|---|---|
| B1 | Chia theo sự cố 80:20, phân tầng theo nhãn sự cố, 5 hạt (42, 7, 13, 21, 99) |
| B2 | Chia theo thời gian: train là sự cố mở và đóng trước 01/5/2016 (13.087 sự cố, 32 nhãn 1); test là sự cố mở trong tháng 5 (7.192 sự cố, 18 nhãn 1) |
| B3 | Bỏ `closed_code` (chỉ biết sau khi xong, đã điền sẵn ở 99,6% dòng đầu) |
| B4 | Bỏ `opened_at` (giờ mở gần như là dấu vân tay của sự cố) |
| B5 | Đổi nhãn: 1 nếu `resolved_at − opened_at > 72 giờ` |
| B6 | Bộ mã hoá chỉ fit trên train; giá trị lạ ở test nhận mã −1 |
| B7 | Không xử lý lệch lớp (bỏ SMOTE) |
| B8 | Trọng số lớp thay SMOTE (`scale_pos_weight` = số âm/số dương; LR `class_weight="balanced"`) |

Đường cộng dồn: G1 = B1 + B4 + B6 (5 hạt) → G2 = G1 + bỏ `closed_code` (5 hạt) → G3 = G2 + nhãn 72 giờ (5 hạt) → G4 = G3 nhưng chia theo thời gian, train chỉ gồm sự cố mở trước 28/4 và dòng sự kiện trước 01/5 → G5 = khối R, một dòng mỗi sự cố tại giờ mở + 4.
Bỏ `opened_at` ngay từ G1 vì cột này gần như riêng cho từng sự cố: khi bộ mã hoá chỉ học trên train thì 68-69% dòng test của G1-G3 và 100% của G4 sẽ nhận mã −1, làm lẫn "hết rò rỉ" với "hỏng một cột". Tác động riêng của việc bỏ cột đo ở B4.
Giới hạn của B5, G3, G4: bước bỏ dòng của bài đã loại 1.556 sự cố thiếu `resolved_at`, gần như đều được giải quyết ngay lúc mở nên thật ra là đúng hạn. Tỉ lệ trễ ở ba bước này vì vậy cao hơn thực tế. Giữ nguyên để cùng quần thể với C0, và nêu giới hạn này khi in số.
Tại G2 (nhãn hiếm nhất) và tại khối R chạy đủ ba cách xử lý lệch lớp: không làm gì, trọng số lớp, lấy mẫu lại (G2 dùng SMOTE như bài; R dùng RandomOverSampler vì dữ liệu phân loại không nên nội suy). Lấy mẫu lại chỉ fit trong phần train.
Từ G1 trở đi, ngưỡng chọn trên validation: 20% sự cố của train (ngẫu nhiên theo sự cố ở G1-G3, muộn nhất theo thời gian ở G4, phần học trước đó phải mở sớm hơn đầu validation ít nhất 72 giờ), lấy ngưỡng có MCC cao nhất. Báo cả ngưỡng 0,5. Chọn ngưỡng xong KHÔNG học lại trên cả train; vì vậy G1-G4 học trên ít dữ liệu hơn C0, còn tác động riêng của cách chia đọc ở B1 (học trên cả train).

## C. Khối S: Caturkusuma, Alzami, Nurhindarto, Sulistiyono, Irawan, Kusumawati 2025

Sinkron 9(1), tr. 8 trở đi. DOI đăng ký là **10.33395/sinkron.v9i1.14310**; dòng đầu trang trong PDF in 14307, mã đó thuộc một bài khác. PDF: `../01_literature/papers/sinkron2025duration/paper_01.pdf`.

### C1. Những gì bài nêu

| Mục | Nội dung | Loại, trang |
|---|---|---|
| Mẫu | Mỗi sự cố một dòng, dòng có trạng thái Closed; 24.918 sự cố | [BÀI] tr. 14 |
| Bỏ | 9 sự cố có thời lượng 0 → còn 24.909 | [BÀI] tr. 14; đếm lại đúng 9 |
| Đích | `closed_at − opened_at`, đơn vị giờ | [BÀI] tr. 14 |
| Bỏ cột | cmdb_ci, problem_id, rfc, vendor, caused_by; number, sys_mod_count, incident_state, active | [BÀI] tr. 15 |
| Tách giờ | sys_created_at, opened_at, sys_updated_at, resolved_at, closed_at thành year, month, day, weekday, hour | [BÀI] tr. 15 |
| Đặc trưng | 47 cột trong Hình 4: 25 phần giờ và 22 cột còn lại (có made_sla, closed_code, resolved_by, sys_updated_by) | [BÀI] Hình 4 tr. 16 |
| Thiếu | Mode cho caller_id, closed_code, location "và tương tự"; cột giờ điền từ cột giờ tương tự; còn lại "unknown" | [BÀI] tr. 15 |
| Mã hoá, chia | Label encoder; 80:20 | [BÀI] tr. 15 |
| Mô hình | RandomForestRegressor, `random_state` 42 | [BÀI] tr. 15 |
| Không nêu | Hạt chia, siêu tham số, cột nào điền từ cột nào, thứ tự điền và chia, phiên bản; bước chọn đặc trưng bằng phân tích tương quan (tr. 8 và 11 nói có làm, không nêu ngưỡng hay cột bị bỏ) | |
| Lệch nhỏ khi đếm lại | 16 trong 18 số giá trị thiếu ở tr. 15 khớp tuyệt đối. Hai số khác: opened_by (bài 417, đếm 714), resolved_at (bài 99, đếm 1.556) | [SUY] |

Số đã in: MAE 14,33 giờ, RMSE 69,8 giờ, R² 0,98 (Bảng 4 tr. 15). Độ quan trọng cao nhất: sys_updated_month, closed_month, made_sla, sys_created_month, opened_month, resolved_month (tr. 15). Bài đổi MAE thành 0,63 ngày và RMSE thành 2,84 ngày; chia 24 thì được 0,60 và 2,91.
Hình 5 (tr. 16) vẽ RMSE kiểm khoảng 360 giờ ở 20.000 mẫu, đọc bằng mắt, cao hơn nhiều so với 69,8. Giả thuyết của ta: Hình 5 dùng `learning_curve` với 5 phần không xáo trộn (24.909 × 0,8 = 19.927, khớp trục hoành), còn Bảng 4 dùng chia ngẫu nhiên. S-A3 vẽ lại đường này: **chỉ mô tả, không phán quyết**.
Biết trước khi chạy: với hạt chia 42, độ lệch chuẩn của đích ở test là 583 giờ, trong khi số đã in ngụ ý khoảng 494 giờ. Cách chia của bài nhiều khả năng khác ta.

### C2. Giai đoạn A

Dòng Closed cuối cùng của mỗi sự cố. Điền thiếu trước khi chia [TA]: mode cho caller_id, opened_by, sys_created_by, location, category, subcategory, closed_code; "Unknown" cho u_symptom, assignment_group, assigned_to, resolved_by; sys_created_at ← opened_at; resolved_at ← closed_at. LabelEncoder fit trên toàn bộ; `reassignment_count`, `reopen_count` ép về số nguyên, không mã hoá. Thứ tự cột: 22 cột gốc theo CSV, rồi 25 phần giờ theo thứ tự cột trong CSV và year, month, day, weekday, hour.

| Biến thể | Nội dung |
|---|---|
| **S-A1 (chính)** | Mặc định sklearn 1.8.0 (100 cây), `random_state` 42, chia hạt 42; thêm hạt chia 7, 13, 21, 99 để xem dao động |
| S-A2 | Như S-A1 hạt 42, `max_features=1/3` (bài mô tả chọn ngẫu nhiên m < M đặc trưng, tr. 11) |
| S-A3 | `learning_curve(cv=5, shuffle=False, train_sizes=linspace(0.1,1,5), scoring="neg_root_mean_squared_error")` |

### C3. Giai đoạn B

Gốc: S-A1 hạt 42. Mỗi dòng đổi một thứ:

| Mã | Đổi |
|---|---|
| T1 | Bỏ 10 cột phần giờ của closed_at và sys_updated_at (ở dòng Closed hai mốc này trùng nhau ở mọi sự cố) |
| T2 | Bỏ mọi cột chỉ có sau khi xong: phần giờ của closed, resolved, sys_updated; sys_updated_by, made_sla, closed_code, resolved_by. Còn 28 cột |
| T3 | Đổi đích: `resolved_at − opened_at`; bỏ sự cố thiếu resolved_at |
| T4 | Chia theo thời gian: train mở và đóng trước 01/5 (14.175); test mở trong tháng 5 (7.508) |
| T5 | Điền thiếu và mã hoá chỉ fit trên train |

Cộng dồn: U1 = T2 + T5 → U2 = U1 + T4 → U3 = U2 + T3, đặc trưng là 14 đầu vào và quần thể như khối R; train là phiếu mở trước 01/5 có `resolved_at` trước 01/5.
Giới hạn: T3 bỏ 1.556 sự cố thiếu `resolved_at` (gần như đều giải quyết ngay lúc mở), nên đích trung bình cao hơn thực tế. T4 và U2 đòi "đóng trước 01/5", bỏ 60% sự cố mở từ 16 đến 30/4, và phần bị bỏ kéo dài hơn phần giữ (trung vị 143 so với 121 giờ). U3 cũng thiên về phiếu ngắn vì phải chờ `resolved_at`.
Chia theo sự cố không áp dụng: mỗi sự cố chỉ có một dòng; vẫn chạy kiểm tra L1 để xác nhận.
Mốc bắt buộc: (1) đoán trung vị của train (MAE khoảng 192 giờ trên toàn bộ dữ liệu); (2) **phép trừ không cần học**: ghép year, month, day, hour của closed_at và opened_at rồi trừ, MAE 0,421 giờ, RMSE 0,504 giờ. Mốc 2 cho thấy đích tính thẳng được từ đầu vào của bài.
Lệch lớp không áp dụng cho hồi quy; thay bằng báo độ lệch của đích và MAE theo năm nhóm ngũ phân vị.

## D. Khối R: thiết lập của bài tập

- Giờ dự đoán t = `opened_at` + 4 giờ. Mọi giá trị lấy từ dòng nhật ký cuối cùng có `sys_updated_at ≤ t`, kể cả `priority`.
- Quần thể: ưu tiên 3-4 và trạng thái tại t khác Resolved, Closed. Nhãn 1 nếu `resolved_at − opened_at > 72 giờ`.

| Tập | Sự cố mở trong | Số lượng | Tỉ lệ trễ | Dùng để |
|---|---|---|---|---|
| FIT | [01/3, 14/4) | 7.997 | 62,1% | Học, dò siêu tham số |
| VAL | [17/4, 28/4) | 1.038 | 57,4% | Chọn cách xử lý lệch lớp, ngưỡng, hiệu chỉnh |
| TEST | [01/5, 01/6) | 3.232 | 54,5% | Chấm đúng MỘT lần |

Khoảng trống 72 giờ giữa các tập bảo đảm nhãn của tập trước đã biết khi tập sau bắt đầu. Trong tháng 3-5, 7 sự cố chưa có dòng nhật ký nào tại t bị loại, và 2 phiếu đủ điều kiện nhưng thiếu `resolved_at` cũng bị loại. Phần lớn phiếu thiếu `resolved_at` (1.534 trong 1.537 phiếu mức 3-4) đã ở trạng thái Resolved ngay lúc mở, nên không phải phiếu cần chấm tại t; quần thể của khối R không bị ảnh hưởng.
Lớp trễ là lớp ĐA SỐ; lớp ít là "không trễ". Phải báo precision, recall, F1 cho cả hai lớp.

**Đầu vào của R3 và R4: đúng 14 trường của FR-02 trong báo cáo, không thêm không bớt**: priority, impact, urgency, category, subcategory, location, assignment_group, u_symptom, contact_type, reassignment_count, sys_mod_count (đều tại t); giờ mở (0-23), thứ trong tuần (0-6); số phiếu nhóm đang giữ tại t.
Số phiếu nhóm đang giữ = số sự cố KHÁC, mọi mức ưu tiên, mà dòng nhật ký cuối có `sys_updated_at ≤ t` ghi cùng `assignment_group` và trạng thái khác Resolved, Closed; phiếu chưa có nhóm thì bằng 0. Hai cột đếm ép về số nguyên. Không dùng mã cá nhân.
Tiền xử lý fit trên FIT: giá trị thiếu, mức lạ và mức có dưới 20 dòng ở FIT đều thành `UNKNOWN`, như FR-02. LightGBM dùng cột phân loại gốc; LR dùng one-hot và StandardScaler.

**Đối thủ**
- R0: chọn ngẫu nhiên tối đa 50 phiếu trong danh sách mỗi ngày. Giá trị kỳ vọng tính thẳng, cùng cách gộp với Precision@50: **56,9%**. Kèm mốc phân loại "đoán toàn bộ là trễ".
- R1: **thứ tự của luật hiện tại, áp trên phiếu mới tới mốc 4 giờ**: ưu tiên, rồi mở trước; 591/1.078 = **54,8%**. Đây KHÔNG phải phép đo quy trình hiện tại. Quy trình thật xếp cả phiếu tồn từ những ngày trước; một phép đếm riêng trên hàng chờ có phiếu tồn thì luật này trúng 85,4%, ngẫu nhiên 73,1%, và 76% số phiếu nó chọn chỉ còn dưới 24 giờ (`../report/checks/open_queue_stdout.txt`). Vì vậy không được viết "luật hiện tại kém hơn ngẫu nhiên"; điều nói được là luật hiện tại phát hiện muộn.
- R2: **luật SQL**, tỉ lệ trễ ở FIT theo cặp (assignment_group, subcategory); cặp dưới 20 phiếu thì lùi về nhóm, nhóm dưới 20 thì lùi về tỉ lệ chung. Thiếu nhóm hoặc loại con tính là một giá trị riêng. Ở FIT có 963 cặp, 91,5% dưới 20 phiếu; 41,4% phiếu TEST phải lùi về nhóm.
- R3: Logistic Regression, C ∈ {0,1; 1; 10}. R4: LightGBM, num_leaves ∈ {15, 31}, min_child_samples ∈ {20, 50}, n_estimators ∈ {200, 400}, learning_rate 0,05, `deterministic=True`, `random_state` 42.
- **Bằng điểm, mọi mốc R1-R4**: phiếu mở trước đứng trước, rồi `number` tăng dần (581/3.232 phiếu TEST trùng phút mở với phiếu khác cùng ngày).
- Ba cách xử lý lệch lớp cho R3 và R4: không làm gì; `class_weight="balanced"`; RandomOverSampler `random_state` 42, chỉ trong FIT.
- **Phạm vi**: mọi đối thủ R0-R4 xếp hạng CÙNG một tập phiếu, mỗi phiếu đúng một lần ở tuổi 4 giờ, nên so sánh giữa chúng công bằng. Khối R không đo hàng chờ có phiếu tồn và không nói gì về hiệu quả so với quy trình hiện tại.

**Dò** trong FIT, ba lượt theo thời gian, chỉ số PR-AUC lớp trễ, không xử lý lệch lớp: học trước 17/3 kiểm [20/3, 27/3); học trước 24/3 kiểm [27/3, 03/4); học trước 31/3 kiểm [03/4, 14/4). Lấy trung bình ba lượt.
**Chọn** trên VAL: với mỗi mô hình lấy cách xử lý lệch lớp có PR-AUC cao nhất; hiệu chỉnh Platt fit trên VAL (scikit-learn 1.8.0 đã bỏ `cv="prefit"`: dùng `CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")`); ngưỡng MCC cao nhất trên VAL, chỉ dùng cho bảng nhầm lẫn, precision, recall, F1, MCC, không dùng để lập danh sách. Không học lại sau VAL. Chạy và lưu L1, L4-L9, L10a, L11 rồi ghi `raw/R_selection.json`, TẤT CẢ trước khi chấm TEST. Sau đó chấm một lần cho mọi cấu hình; cấu hình đã chọn là kết quả chính, còn lại là mô tả.
**Danh sách ngày, định nghĩa duy nhất** (dùng cho Precision@50, recall@50, NF-05 và cho báo cáo): danh sách của ngày làm việc D gồm các phiếu có t nằm trong khoảng (19:00 của ngày làm việc liền trước, 19:00 của D]; lấy tối đa 50 phiếu có xác suất trễ cao nhất. Phiếu tới t sau 19:00, ban đêm hoặc cuối tuần rơi vào danh sách của ngày làm việc kế tiếp. Không lọc thêm theo p*. Trong ngày, người dùng mở lúc nào thì thấy 50 phiếu cao nhất trong số đã tới t; Precision@50 chấm tại lúc chốt 19:00.
Ngày làm việc = thứ Hai tới thứ Sáu, không trừ ngày lễ. Tập chấm: phiếu TEST có D trong tháng 5: 22 ngày, 3.190 phiếu, 1.753 trễ, 1.078 lượt chọn (2 ngày có dưới 50 phiếu). 42 phiếu TEST rơi vào danh sách ngày 01/6 nên chỉ dùng cho ECE, PR-AUC và chỉ số phân loại. Danh sách ngày 02/5 chỉ chấm 170 phiếu mở từ 01/5. Theo định nghĩa trên, danh sách này còn 60 phiếu mở 29-30/4 (37 trễ); chúng nằm trong khoảng trống 72 giờ trước TEST nên không chấm. Tính đủ thì R1 là 608/1.078 = 56,4%, R0 là 57,2%. In thêm một dòng mô tả Precision@50 của R0-R4 khi bỏ ngày 02/5 (21 ngày, 1.028 lượt; R0 57,7%, R1 577/1.028 = 56,1%); không dùng để phán.
Precision@50 = tổng số trúng / tổng lượt chọn. Mô hình hoàn hảo đạt 1.065/1.078 = 98,8%. Recall@50 in cả hai cách: trung bình các ngày (trần 64,6%) và gộp (trần 60,8%).
Giới hạn: chấm lúc chốt ngày lạc quan hơn lúc dùng thật, vì người xem lúc trưa chưa thấy phiếu tới buổi chiều (trung vị 51 phiếu có mặt lúc 7:00, 127 lúc 17:00, 160 lúc 19:00, tháng 4-5).

**Ngưỡng chi phí p***: chỉ có một cách xác định là công thức của báo cáo, p* = C_xem/(r × C_trễ), không dò trên dữ liệu. Với các giả định của báo cáo (5 phút × 8 USD/giờ = 0,667 USD; C_trễ = 20 USD; r = 0,3): tỉ số chi phí là 30 và **p* = 0,11**. p* không tham gia lập danh sách; chỉ in số lượt chọn của R4 có xác suất dưới 0,11 để cho biết sức xem 50 phiếu có phải là ràng buộc thật hay không.

**Cổng triển khai, phần đo offline** (danh sách duy nhất, bằng mục 3.4 của báo cáo). LightGBM qua cổng khi đạt cả năm, xét trên ước lượng điểm:
1. Precision@50 ≥ 65%.
2. Precision@50 ≥ luật SQL (R2) + 5 điểm.
3. Precision@50 ≥ Logistic Regression (R3) + 2 điểm.
4. ECE ≤ 0,08, sau Platt, trên cả 3.232 phiếu TEST.
5. NF-05: sáu địa điểm có từ 100 phiếu TEST (Location 204, 161, 143, 108, 93, 51), recall@50 gộp của mỗi nơi ≥ một nửa recall@50 gộp chung.

Precision@50 > 95% thì dừng để soát rò rỉ. p95 của báo cáo ghi "không đo", vì ở đây không có dịch vụ chạy thật; vì vậy câu kết luận là "qua (hoặc trượt) phần offline của cổng", không phải "được triển khai".
**Không thuộc cổng, chỉ báo cáo**: mục tiêu Precision@50 75%, mục tiêu ECE 0,05, recall@50, PR-AUC so với R2. Với K cố định, recall@50 gộp suy thẳng từ Precision@50: 65% ứng với 65,8% trần, 75% ứng với 75,9% trần. Đặt thêm ngưỡng recall 75% trần sẽ ngầm đòi Precision@50 khoảng 74% và mâu thuẫn với mốc 65%.
Không sửa ngưỡng sau khi thấy số.

## E. Khối M: Mishra và cs. 2026 (tuỳ chọn, trần 30 phút)

PLoS ONE, DOI 10.1371/journal.pone.0340167. PDF: `../01_literature/papers/mishra2026leakage/paper_01.pdf`. **Chạy được trên laptop**: gói Zenodo có sẵn CSV 100.000 dòng, 40 MB. Không cần Colab.

**Gói và bài khác nhau, phải nêu trung tính:**

| Điểm | Bài | Gói (đếm lại) |
|---|---|---|
| Thời gian | 01/2013 đến 12/2017 (tr. 5) | build_year chỉ có 2011 và 2012 |
| Dự án, ngôn ngữ | Hơn 1.000 dự án, 4 ngôn ngữ (tr. 5) | 116 dự án, 3 ngôn ngữ, 96,4% Ruby |
| Tỉ lệ build thành công | 70% (tr. 5, 10) | 60,5% |
| Cách chia | Theo thời gian (tr. 7) | Mã `train_travistorrent.py` chia ngẫu nhiên phân tầng, hạt 42 |
| Siêu tham số RF | 100 cây, sâu 10, min split 10, min leaf 4, trọng số lớp cân bằng (tr. 8) | 100 cây, sâu 10, còn lại mặc định |
| Đơn vị | Build | Mỗi dòng một job: 18.095 build cho 100.000 dòng; 98,1% dòng trùng mọi đặc trưng "sạch" với dòng khác |
| Đầu vào "sạch" | 31 đầu vào, có 9 chỉ số độ phức tạp mã, 6 cấu trúc test, 5 lịch sử build (tr. 6) | Mã dùng 34 cột, trừ 3 cột hằng còn 31, gồm cả tên dự án và tên nhánh; chỉ 2 trong 31 đầu vào bài nêu tên có cột trùng tên trong CSV (gh_sloc, tr_build_number) |
| Accuracy của RF | Bảng 7 ghi 82,73%; bảng nhầm lẫn ở Bảng 8 tính ra 85,24% | |
| Tỉ lệ đạt ngụ ý từ Bảng 7 | Ba dòng LR, DT, GB khớp tập kiểm có 60,4-60,5% build đạt; bài viết 69,5% | 60,5% |
| Gradient Boosting | Sâu 4, subsample 0,8 (tr. 8) | Sâu 5, không đặt subsample |
| Loại 3 (sao, fork, theo dõi) | Có, thêm 0,66 điểm (Bảng 6) | Không có cột nào, nên không chạy được mốc 97,80% |

DOI dữ liệu 10.5281/zenodo.1254890 mà bài dẫn hiện mở ra một bản ghi không liên quan. Vì những khác biệt này, khối M là "tái lập từ gói công bố", không phải "tái lập từ mô tả của bài".

Số đã in: RF sạch accuracy 82,73%, ROC-AUC 91,38%, F1 89,80%, precision 86,34%, recall 93,55%, MCC 0,637; bảng nhầm lẫn TP 13.004, FN 896, FP 2.057, TN 4.043 (Bảng 7-8, tr. 12-14). LR 61,55%; GB 81,34%; DT 79,50%. Đối chiếu của M-A1 là số ở Bảng 7; số 85,24% từ Bảng 8 in cạnh, không dùng để phán. Thêm loại 1: 94,67%; thêm loại 2: cộng dồn +14,41 điểm, tức 97,14%; thêm loại 3: 97,80% (Bảng 6, tr. 12). Với cùng 97,80%, bài ghi 45 cột ở Bảng 6 và 66 cột ở Bảng 5 (tr. 11); ROC-AUC có rò rỉ là 99,56% ở Bảng 5 và 99,12% ở Bảng 13 (tr. 18). In cả hai, không dùng để phán.

| Mã | Nội dung |
|---|---|
| **M-A1 (chính)** | 34 cột trong hàm `get_pre_build_features()` của mã công bố, viết lại: LabelEncoder toàn bộ, trung vị, bỏ cột hằng (còn 31), chia ngẫu nhiên phân tầng hạt 42, StandardScaler; RF, LR, GB như mã |
| M-A2 | Như M-A1, RF theo siêu tham số ở tr. 8 |
| M-A3 | M-A1 (RF) + loại 1: tr_status, tr_log_status, tr_log_bool_tests_failed |
| M-A4 | M-A3 + loại 2 theo file phân loại của gói (cột nào có trong CSV), cộng các cột cùng nguồn sau build: tr_log_testduration, test_pass_rate, test_suite_success_rate, test_execution_time_min, build_duration_minutes, quality_score, tr_log_num_tests_failed, tr_log_num_test_suites_failed |
| M-A5 | M-A4 bỏ `tr_status` và `quality_score`. Cả hai tách nhãn 100% trong CSV: tr_status trùng nhãn; quality_score nằm trong 75-100 ở mọi dòng đạt và 0-50 ở mọi dòng trượt |
| M-B1 | M-A1 (RF), chia theo `tr_build_id`, 5 hạt |
| M-B2 | M-A1 (RF), chia theo thời gian: build id < 1.124.684 để học (79.998 dòng), còn lại để kiểm (20.002 dòng, 4.035 build) |
| M-B3 | M-B2, mỗi build giữ một dòng, bộ mã hoá và trung vị chỉ fit trên train |

Không dùng `build_success.1` (bản sao nhãn) và hai cột `rolling_avg_duration_*` (không rõ có tính build hiện tại không). Nếu khối M không chạy, báo cáo ghi "chưa tái lập Mishra", và phần B3/T2 ở trên chỉ được gọi là "phép bỏ cột rò rỉ tương tự trên UCI 498, không phải tái lập Mishra".

## F. Chỉ số bắt buộc cho mọi lần chạy phân loại

1. Số mẫu và tỉ lệ mỗi lớp ở train, validation, test, trước và sau khi lấy mẫu lại.
2. Accuracy đặt cạnh mốc lớp đa số; balanced accuracy; MCC; precision, recall, F1 của lớp ít; bảng nhầm lẫn; `auc_hard`; `auc_prob`; PR-AUC (average precision) của lớp ít, cạnh mốc bằng tỉ lệ lớp đó. Khối R thêm PR-AUC của lớp trễ.
3. Precision@50 và recall@50 mỗi ngày: khối R. Ở F và M ghi "không áp dụng": đơn vị là dòng sự kiện hoặc job, không phải danh sách phiếu một ngày.
4. Hiệu chỉnh: Brier, ECE 10 nhóm bằng số lượng, độ dốc và hệ số chặn; đo trước và sau Platt, cho cả ba cách xử lý lệch lớp (G2 và R).
5. Chênh train trừ test của PR-AUC và balanced accuracy.
6. Theo nhóm (khối R): ưu tiên 3 và 4; nhóm xử lý có ≤ 50, 51-300, > 300 phiếu ở FIT (408, 1.864, 960 phiếu test). Ô dưới 50 phiếu chỉ in số đếm và ghi "quá ít" (ưu tiên 4 có 42 phiếu).

Hồi quy (S): MAE, RMSE, R², sai số tuyệt đối trung vị, hai mốc ở C3, chênh train và test.

**Mức đổi ở giai đoạn B** (định nghĩa duy nhất):
- Chỉ số chính: `auc_prob` cho F và M; MAE chia MAE của mốc trung vị cho S. Các chỉ số khác in kèm.
- Số chính là hạt 42, trừ đi gốc cũng ở hạt 42. Bốn hạt kia chỉ in nhỏ nhất và lớn nhất.
- Gốc: B1-B8 và G1 so với C0; G2 so với G1; G3 so với G2; G4 so với G3. T1-T5 và U1 so với S-A1; U2 so với U1. M-A2 tới M-A5, M-B1, M-B2 so với M-A1 (RF); M-B3 so với M-B2.
- B7, B8 in thêm F1 và MCC ở ngưỡng 0,5.
- B5 và G3 đổi nhãn: lớp 1 từ 0,25% thành 50,6% số dòng, nên lớp ít chuyển từ lớp 1 sang lớp 0. KHÔNG in mức đổi của PR-AUC, F1, precision; chỉ in hai giá trị cạnh nhau kèm tỉ lệ lớp.
- G4→G5 và U2→U3 đổi nhiều thứ cùng lúc: in hai số cạnh nhau, không in mức đổi.

**Khoảng tin cậy**: bootstrap theo SỰ CỐ (khối M: theo build), 1.000 lượt, seed 2026, phân vị 2,5 và 97,5; tính bằng trọng số trên mảng đã sắp để không chậm. Precision@50: lấy mẫu lại sự cố trong từng ngày rồi xếp hạng lại; thêm bản lấy mẫu lại theo ngày để đối chiếu. Phán quyết Δ Precision@50 dùng bản lấy mẫu sự cố trong từng danh sách ngày. Hai cấu hình cùng tập test thì tính mức đổi theo cặp; khác tập test thì tính không theo cặp. Khoảng này không gồm dao động do học lại; dao động theo 5 hạt chia báo riêng bằng nhỏ nhất và lớn nhất.

## G. Kiểm tra tự động, ghi `derived/checks.csv` (run_id, check_id, value, threshold, status, detail)

| Mã | Kiểm gì | PASS khi |
|---|---|---|
| L1 | Cùng sự cố (build) ở hai phía | 0 |
| L2 | Dòng test trùng tuyệt đối mọi đặc trưng với một dòng train | ≤ 1% số dòng test; ghi thêm tỉ lệ trùng cả nhãn |
| L3 | Gần trùng: trùng mọi cột sau khi bỏ cột đếm và cột giờ | Không cặp nào cùng sự cố. Khác sự cố thì WARN kèm tỉ lệ |
| L4 | Giờ biết nhãn muộn nhất của train ≤ giờ dự đoán sớm nhất của test. Nhãn 72 giờ: biết ở mở + 72 giờ | Đúng với mọi dòng |
| L5 | Dòng test mà đáp án đã biết tại giờ của dòng đó | 0 |
| L6 | Đặc trưng chỉ có sau giờ dự đoán: closed_at, resolved_at, closed_code, resolved_by, made_sla và cột suy ra; ở dòng Closed thêm sys_updated_*; loại 1 và 2 của M | Không có cột nào; ở khối R, mọi cột ngoài 14 đầu vào cũng là FAIL |
| L7 | Bộ mã hoá, chuẩn hoá, điền thiếu, tỉ lệ theo nhóm, chọn đặc trưng chỉ fit trên train: thay test bằng dữ liệu xáo rồi fit lại | Tham số đã học không đổi |
| L8 | Lấy mẫu lại chỉ trong train; validation, test giữ tỉ lệ gốc | Đúng |
| L9 | Quét từng đặc trưng: mô hình một biến (cây sâu 3) học trên train, AUC trên validation; giai đoạn A không có validation thì dùng test | AUC ≤ 0,90; từ 0,80 thì WARN |
| L10a | Xáo nhãn train theo dòng rồi học lại, 3 hạt (1, 2, 3), xét TRUNG BÌNH `auc_prob`. Chỉ chạy cho F-C0 và F-G4 (đo trên test) và R4 đã chọn (đo trên VAL). Lần khác ghi NA | R4: 0,45-0,55. F: 0,40-0,60 (ít ca) |
| L10b | Xáo nhãn giữa các SỰ CỐ trước khi chia, giữ số sự cố nhãn 1, dòng cùng sự cố cùng nhãn; 5 hạt. Chạy cho F-C0, F-B1, F-B4; khối M theo build cho M-A1, M-B1 | Trung bình `auc_prob` ≤ 0,60 |
| L11 | Còn chuỗi `?` hoặc giá trị thiếu sau tiền xử lý | 0; in bảng số thiếu theo cột |
| L12 | Giá trị phân loại ở test chưa có ở train | ≤ 5% mỗi cột, quá thì WARN |
| L13 | Test chấm một lần: `R_selection.json` có trước, mỗi cấu hình đúng một dòng kết quả | Đúng |
| L14 | Chênh PR-AUC train trừ test | ≤ 0,10, quá thì WARN |

**L10b là phép thử chính cho khối F.** Nhãn lúc này là ngẫu nhiên giữa các sự cố, nên không có gì để học ngoài việc nhận ra sự cố. Nếu điểm vẫn cao thì điểm cao đến từ chỗ dòng của cùng một sự cố nằm ở cả hai phía. Nếu F-B1 đưa điểm về quanh 0,5 thì lời giải thích đó đứng vững.
Giai đoạn A: giữ lựa chọn của bài kể cả khi FAIL; ghi FAIL, không sửa, không dừng.
Giai đoạn B: mỗi dòng chỉ sửa một thứ nên các lỗi khác vẫn FAIL, đó là chủ ý. Chỉ khối R, U3 và M-B3 phải đạt L1, L4-L8 và L11.
Khối R: FAIL ở L1, L4-L8, L11 hoặc L13 thì sửa mã, ghi lý do rồi chạy lại. L1, L4-L9, L10a, L11 phải chạy và lưu TRƯỚC khi chấm TEST, nên việc sửa này không dùng TEST hai lần. L12-L14 chạy sau. Nếu lỗi chỉ lộ ra sau khi đã chấm TEST thì dừng, báo người phụ trách, và ghi rõ TEST đã bị nhìn thấy. FAIL ở L9, L10a thì dừng báo người phụ trách.

## P2. Script

| Script | Việc | Ra |
|---|---|---|
| `00_setup.py` | Tải, kiểm hash, ghi máy và phiên bản, kiểm mọi số đếm ở P5 | `raw/env.json`, `raw/preflight.json` |
| `common.py` | Đọc dữ liệu, giá trị tại t, chia, chỉ số, bootstrap, L1-L14 | |
| `10_fatimah.py` | Khối F | `raw/F_*.json`, dự đoán từng dòng `raw/F_*.csv.gz` |
| `20_sinkron.py` | Khối S | `raw/S_*` |
| `30_reference.py` | Khối R | `raw/R_*` |
| `50_collect.py` | Bảng, hình, phán quyết theo P6 | `derived/` |
| `40_mishra.py` | Khối M, tuỳ chọn | `raw/M_*` |

Thứ tự: `00 → 30 → 10 → 20 → 50`, rồi mới `40 → 50`. Khối R đi trước vì báo cáo cần nó nhất. Mỗi script có `--smoke_test` (10% sự cố, 1 hạt, 2 lượt Optuna, ghi vào `raw/smoke/`) và chỉ in giờ chạy, không in điểm.

## P3. Thời gian

Chưa đo lần nào; các số dưới là ước lượng, căn cứ duy nhất là cột giây trong Bảng 1 của Fatimah (XGB 5 giây, RF 26 giây trên cùng cỡ dữ liệu, máy khác). Người chạy đo lại bằng smoke test.

| Script | Dự kiến (phút) | Hard timeout (phút) |
|---|---|---|
| 00 | 2 | 5 |
| 30 | 5 | 10 |
| 10 | 18 | 25 |
| 20 | 10 | 15 |
| 50 | 3 | 5 |
| **Lõi** | **38** | **60** |
| 40 | 15 | 30 |

Script trên 5 phút chạy nền và lưu sau mỗi cấu hình; bị ngắt thì chạy tiếp, không làm lại phần đã có.
Nếu smoke test cho thấy lõi vượt 60 phút, cắt theo đúng thứ tự: (1) S-A3 còn 3 cỡ mẫu; (2) số lượt Optuna giảm một nửa; (3) số hạt chia từ 5 xuống 3. Quyết định trước khi thấy điểm và ghi vào `raw/env.json`. **Không cắt kiểm tra L1-L14.**

## P4. Điều gì làm kết quả bỏ đi

| Nguyên nhân | Dấu hiệu | Xử lý |
|---|---|---|
| Sai dữ liệu | Hash hoặc số đếm P5 lệch | Dừng, không chạy tiếp |
| Trộn môi trường | `env.json` của các lần chạy trong một khối khác nhau | Chạy lại cả khối trên một môi trường |
| Đảo ngày và tháng | Có ngày không đọc được, hoặc số đếm tháng lệch | Dừng, sửa định dạng |
| Hết RAM | Tiến trình vượt 20 GB | Dừng cấu hình đó, giảm n_jobs còn 3, chạy lại |
| Không tất định | Chạy lại F-C0 (XGB) và R4 cùng hạt, số khác quá 1e-6 | Ghi mức lệch; nếu làm đổi phán quyết thì báo người phụ trách |
| Nhầm lớp dương | F: lớp 1 = `sla_met`; R: lớp 1 = trễ. Tên lớp ghi trong mọi JSON | Tính lại từ file dự đoán |

Quá nhiệt, turbo và tiến trình khác chỉ ảnh hưởng giờ chạy, không ảnh hưởng điểm; giờ chạy không phải kết quả của bài này. `ddof` không áp dụng: không báo độ lệch chuẩn giữa các hạt.

## P5. Pre-flight, đạt hết mới chạy

| Điều kiện | Phải thấy |
|---|---|
| Người duyệt chấp thuận file này | Có file phán quyết |
| Hash CSV | Khớp mục A |
| Khối F | 138.571 dòng; 345 dòng và 57 sự cố nhãn 1; test hạt 42 có 27.715 dòng, 69 nhãn 1 |
| Khối S | 24.909 dòng, 47 đặc trưng, `made_sla` 15.803 true và 9.115 false trước khi bỏ 9 dòng |
| Khối R | FIT 7.997; VAL 1.038; TEST 3.232; danh sách ngày: 22 ngày, 3.190 phiếu, 1.753 trễ, 1.078 lượt; R1 591/1.078 |
| Khối M | 100.000 dòng, 77 cột, 18.095 build, 116 dự án |
| Ổ D trống | ≥ 5 GB |
| Smoke test | Mọi script exit 0, giờ ước tính trong trần |

Lệnh, chạy bằng Git Bash từ `f38_projct_inividual_mlops/02_experiments/`; cache của pip đặt trên ổ D:
```
python --version                                      # phải là 3.11.9
python -m venv .venv
.venv/Scripts/python -m pip install --cache-dir D:/pip-cache -r requirements.txt
mkdir -p raw && .venv/Scripts/python -m pip freeze > raw/pip_freeze.txt
.venv/Scripts/python 00_setup.py                      # tải, so SHA256 với mục A, kiểm mọi số đếm ở bảng trên; lệch thì exit 1
df -h /d                                              # còn ít nhất 5 GB
( for s in 30_reference 10_fatimah 20_sinkron 50_collect; do .venv/Scripts/python $s.py --smoke_test || exit 1; done ); echo "smoke exit $?"   # phải là 0
```

## P6. Luật phán quyết (khoá trước)

**Fatimah**, dựa vào A1 hạt 42. Accuracy khớp KHÔNG được tính là bằng chứng, vì đoán toàn lớp đa số đã được 0,9975.

| Phán quyết | XGBoost (chính) | Mô hình khác, chấm riêng |
|---|---|---|
| Tái lập được | Precision và recall cùng lệch ≤ 0,05; accuracy lệch ≤ 0,001; XGBoost có F1 cao nhất | DT, RF: F1 và recall cùng lệch ≤ 0,05. LR: accuracy và recall cùng lệch ≤ 0,05 |
| Tái lập gần đúng | Không đạt dòng trên, nhưng F1 lệch ≤ 0,15 và XGBoost có F1 cao nhất | DT, RF: F1 lệch ≤ 0,15. LR: accuracy và recall cùng lệch ≤ 0,15 |
| Không tái lập được | Còn lại | Còn lại |

Căn cứ 0,05: khoảng hai lần sai số chuẩn với 69 ca dương (recall 0,020; precision 0,027). Logistic Regression dùng accuracy và recall vì F1 đã in là 0,009, gần như lúc nào cũng "khớp"; accuracy ở đây có nghĩa vì 0,6910 nằm xa mốc lớp đa số 0,9975.

**Sinkron**, dựa vào S-A1 hạt 42:
- Tái lập được: R² lệch ≤ 0,01, và MAE, RMSE cùng lệch ≤ 15% (12,2-16,5 giờ; 59,3-80,3 giờ).
- Gần đúng: R² lệch ≤ 0,03, và MAE, RMSE cùng lệch ≤ 50%.
- Không tái lập được: còn lại. Nếu số đã in nằm trong khoảng nhỏ nhất-lớn nhất của 5 hạt chia thì ghi thêm câu đó, không đổi phán quyết.

**Mishra**, chỉ dựa vào accuracy và ROC-AUC của M-A1 (RF), so với 82,73% và 91,38%:
- Tái lập được từ gói: cả hai cùng lệch ≤ 1,0 điểm. Gần đúng: cả hai cùng lệch ≤ 3,0 điểm. Không tái lập được: còn lại.
- Mức chênh do cột rò rỉ (M-A3, M-A4, M-A5 trừ M-A1) chỉ mô tả, in cạnh +11,94 và +14,41 của bài, không phán quyết.

Biến thể khác khớp hơn biến thể chính thì ghi "khớp dưới lựa chọn X do ta giả định"; phán quyết giữ nguyên. Kết quả TỐT HƠN số đã in quá dung sai cũng là không khớp.

**Khối R**: "ML hơn luật SQL" khi cận dưới khoảng tin cậy 95% của Δ Precision@50 (LightGBM trừ R2, theo cặp) > 0. "Qua phần offline của cổng" khi đạt đủ năm điều ở mục D. Hai câu trả lời riêng, có thể khác nhau. Đây là so sánh chính duy nhất; các so sánh khác chỉ mô tả, không gọi là có ý nghĩa thống kê.

**Dừng**: vượt hard timeout; pre-flight lệch; R có Precision@50 > 95%; đủ 60 phút lõi thì dừng, lưu, báo phần chưa xong. Không tự thêm biến thể. Không dò tiếp để cho khớp số của bài.

**Cách viết kết quả**: "Với các lựa chọn bài nêu và phần ta tự chọn, kết quả là...". Không viết bài sai hay gian lận: không khớp có thể do phần bài không nêu, do phiên bản thư viện, hoặc do ta. Điều kiểm được bằng dữ liệu (công thức nhãn, số dòng, cột có trong Hình 2 và Hình 4) thì nêu thẳng kèm trang.

## P7. Máy, môi trường, phê duyệt

| Khối | Môi trường |
|---|---|
| F, S, R, M | Legion Y545 (BIOS 81Q6, i7-9750H, 32 GB, Windows 11), môi trường ảo `02_experiments/.venv` trên ổ D, chỉ dùng CPU, 6 luồng (`n_jobs=6`, `OMP_NUM_THREADS=6`) |
| Colab miễn phí | Chỉ là đường lùi cho khối M nếu laptop không chạy được; khi đó chạy lại TOÀN BỘ khối M trên Colab |
| Docker | Không dùng: ổ C còn 22 GB và file đĩa của Docker từng làm đầy ổ này |

Python 3.11.9; numpy 2.2.6; pandas 2.3.3; scipy 1.16.3; scikit-learn 1.8.0; imbalanced-learn 0.14.2; xgboost 3.2.0; lightgbm 4.7.0; optuna 5.1.0; matplotlib 3.10.8; joblib 1.5.3; threadpoolctl 3.6.0. Người chạy ghi `requirements.txt` đúng các dòng này và lưu `pip freeze`. Mỗi JSON kết quả ghi hostname, CPU, phiên bản, hạt, lệnh, giờ bắt đầu và kết thúc. Không so số giữa hai máy trong một bảng.

Chi phí 0 đồng. Phê duyệt ngày 28/12/2026, chỉ cho phép tái lập trong bài tập.

## P8. Sản phẩm phải nộp

- `derived/metrics.json`: mỗi số một mã, kèm run_id và đường dẫn file gốc.
- `derived/table_published_vs_ours.csv`: từng số đã in, trang, số của ta, khoảng tin cậy, lệch, phán quyết.
- `derived/table_ablation.csv`: C0, B1-B8, G1-G5; S-A1, T1-T5, U1-U3; mức đổi và khoảng tin cậy.
- `derived/table_imbalance.csv`: ba cách xử lý ở G2 và R, tỉ lệ lớp, chỉ số, hiệu chỉnh trước và sau.
- `derived/table_reference.csv`: R0-R4 so với từng điều của cổng (đạt, trượt, không đo); recall@50, PR-AUC; bảng theo nhóm và sáu địa điểm.
- `derived/checks.csv`: L1-L14 cho mọi lần chạy, kể cả NA kèm lý do.
- Bốn hình PNG: điểm đã in và điểm tái lập; đường cộng dồn C0 → G5; đường hiệu chỉnh khối R; Precision@50 của R0-R4 có khoảng tin cậy.
- `RUN_LOG.md`: lệnh, giờ thật, sự cố, mọi chỗ lệch so với file này. `SHA256SUMS` cho `raw/` và `derived/`.

## Công trình liên quan, không tái lập

Swain và Garza 2023, *Key Factors in Achieving Service Level Agreements (SLA) for Information Technology (IT) Incident Resolution*, Information Systems Frontiers 25(2):819-834, DOI 10.1007/s10796-022-10266-5, dùng chính bộ UCI 498: dự đoán `made_sla` trên 24.918 dòng Closed, chia ngẫu nhiên 50/50 thành Training và Validation, tỉ lệ phân loại sai thấp nhất 13,93%. Không đưa vào vì không tái lập trung thành được với chi phí nhỏ: mô hình dựng trong SAS Enterprise Miner 15.1 với thiết lập mặc định của phần mềm và chọn biến từng bước theo sai số validation. Báo cáo nêu như công trình liên quan.

## Phụ lục 1. Những thay đổi báo cáo phải chép theo

Nguồn mọi số dưới đây: `feasibility/count_report_mirror_stdout.txt`, trừ chỗ ghi khác.
Quần thể tại t: phiếu có dòng nhật ký tại t = giờ mở + 4, mức ưu tiên tại t là 3-4, trạng thái tại t khác Resolved và Closed, có `resolved_at`.

**1. Danh sách ngày, một câu dùng ở FR-01, FR-04, MG1, mục ngưỡng và mục tự động hoá:**
"Danh sách của một ngày làm việc gồm tối đa 50 phiếu có xác suất trễ cao nhất trong số phiếu tới mốc 4 giờ từ 19:00 ngày làm việc liền trước tới 19:00 ngày đó; phiếu tới mốc ban đêm hay cuối tuần vào danh sách của ngày làm việc kế tiếp."
Bỏ "p ≥ p*" khỏi mọi câu định nghĩa danh sách. Đầu ca 7:00 đã có trung vị 51 phiếu để chọn (trước khi cắt 50). LI1 (xem trong ngày ≥ 80%) đạt được về số học: 84,8% số phiếu để chọn (trước khi cắt 50) có mặt trước 17:00, 91,1% trước 18:00.

**2. Cổng triển khai (mục 3.4, và mọi chỗ nhắc lại).** Danh sách cuối cùng, không thêm điều nào:
Precision@50 ≥ 65%; ≥ luật SQL + 5 điểm; ≥ Logistic Regression + 2 điểm; ECE ≤ 0,08; NF-05 (địa điểm có từ 100 phiếu: recall@50 gộp cả tháng không dưới một nửa recall@50 gộp chung); p95 trong ngân sách (đo khi có dịch vụ, chưa đo offline). Precision@50 > 95% thì dừng để soát rò rỉ.

**3. Dòng MG2.** Bỏ hai ngưỡng "recall ≥ 75% trần" và "PR-AUC ≥ luật SQL". Thay bằng: "Không đặt ngưỡng riêng, chỉ theo dõi: với K = 50, Precision@50 65% ứng với 65,8% trần recall, 75% ứng với 75,9% (gộp, tháng 5)". MG1 giữ 65% / 75%; MG3 giữ 0,08 / 0,05.

**4. p*.** Một cách xác định là công thức chi phí. Đổi ví dụ cho khớp số của chính báo cáo: C_xem = 5 phút × 8 USD/giờ = 0,667 USD, C_trễ = 20 USD, tỉ số 30, r = 0,3, p* = 0,11. Bỏ câu "ngưỡng p* chọn trên validation". Thay bằng: "ngưỡng cho bảng nhầm lẫn chọn trên validation (MCC cao nhất) rồi giữ nguyên; p* tính từ chi phí; sức xem 50 phiếu mới là ràng buộc của danh sách".

**5. FR-02.** Giữ nguyên 14 đầu vào: priority, impact, urgency, category, subcategory, location, assignment_group, u_symptom, contact_type, reassignment_count, sys_mod_count, giờ mở, thứ trong tuần, số phiếu nhóm đang giữ. Thiếu, mã lạ và mã dưới 20 phiếu ở tập học: `UNKNOWN`.

**6. Câu về cách làm hiện tại.** Không viết "kém hơn chọn ngẫu nhiên". Viết: "Trên hàng chờ có cả phiếu tồn, thứ tự hiện tại chọn đúng phiếu trễ 85,4% (ngẫu nhiên 73,1%), nhưng 76% số phiếu nó chọn chỉ còn dưới 24 giờ: nó phát hiện muộn." (nguồn: `report/checks/open_queue_stdout.txt`, 13:00 các ngày làm việc tháng 5). Con số 54,8% ở bảng dưới là thứ tự đó áp trên phiếu mới tới mốc 4 giờ, dùng làm mốc cho mô hình; phải ghi rõ phạm vi này.

**7. Số mốc.**

| Chỗ dùng | Đang ghi | Ghi lại |
|---|---|---|
| Thứ tự hiện tại, áp trên phiếu mới tới mốc 4 giờ, Precision@50 tháng 5 | 51,4% (547/1.064) | **54,8%** (591/1.078) |
| Chọn ngẫu nhiên 50 phiếu mỗi ngày, cùng cách tính | 55,6% | **56,9%** |
| Recall@50 của thứ tự hiện tại, trung bình ngày | 36,7% | **37,4%** (gộp 33,7%) |
| Trần recall@50 tháng 5, trung bình ngày | 65,3% | **64,6%** (gộp 60,8%) |
| Phiếu để chọn mỗi ngày (trước khi cắt 50), tháng 4-5, trung vị (cao nhất) | 154 (261) | **160 (296)** |
| Trong đó sẽ trễ, trung vị (cao nhất) | 81 (177) | **84** |
| Phiếu cần chấm, tháng 3-5 | 12.969 | **12.915**, trung bình 4.305 mỗi tháng |
| Tới t trong một giờ, cao nhất | 89 | **90** |
| Trễ trong phiếu còn mở tại t, tháng 3 / 4 / 5 | 65,1 / 56,4 / 54,7% | 65,1 / **56,7** / **54,5%** |
| Trễ theo nhóm có từ 100 phiếu | 29,6% tới 97,3% | **29,8% tới 97,4%** |
| Cặp nhóm và loại con ở tháng 3-4 | 1.041; 91,0%; 37,5% | **1.039; 91,1%; 38,1%** |

Số tháng 5 chỉ tính phiếu mở từ 01/5, nên danh sách 02/5 thiếu 60 phiếu mở 29-30/4.

**8. Tỉ lệ trễ chung, tính đủ mẫu số.** 1.537 phiếu mức 3-4 thiếu `resolved_at`; 1.534 phiếu đã Resolved ngay phút mở và không phiếu nào trễ, nên phải tính là đúng hạn. Một định nghĩa cho mốc, nhãn lúc chạy thật và A/B: "trễ = resolved_at (giá trị cuối trong nhật ký) trừ opened_at, lớn hơn 72 giờ; phiếu thiếu resolved_at tính là đúng hạn; mẫu số là mọi phiếu mức 3-4 mở trong kỳ". Nhãn lúc chạy thật và A/B phải tính đúng như vậy; nếu lấy trạng thái tại mốc 72 giờ thì tháng 5 là 23,9% (1.750/7.308), thấp hơn 42 phiếu mà không cứu phiếu nào.

| Chỗ dùng | Đang ghi | Ghi lại |
|---|---|---|
| Trễ tháng 3-5 | 35,0% (7.786/22.244) | **32,7%** (7.786/23.781) |
| Tháng 3 / 4 / 5 | 49,6 / 28,0 / 25,6% | **45,2 / 26,4 / 24,5%** |
| Mốc BG1, tháng 5 | 1.792/6.992 | **1.792/7.308** |
| Chấm lúc 0 giờ: còn mở; trễ trong số đó | 99,8%; 26,9% | **94,7%**; 26,9% (tính theo giờ giải quyết) |
| Lúc 1 giờ | 57,2%; 46,9% | **53,8%; 47,0%** |
| Lúc 4 giờ | 48,3%; 55,6% | **45,5%; 55,7%** |
| Lúc 24 giờ | 37,7%; 71,1% | **35,5%**; 71,1% |

Câu giới hạn "6,5% phiếu không có nhãn" đổi thành "6,5% phiếu thiếu giờ giải quyết; gần như tất cả đã xong ngay lúc mở nên tính là đúng hạn". Mọi số suy ra (phiếu tránh được, tỉ lệ cứu cần có, hoà vốn, cỡ mẫu A/B, phiếu đúng mỗi ngày, dung lượng) phải chạy lại `derived_numbers.py` với đầu vào mới, không sửa tay.

**9. Cách chia**: học [01/3, 14/4), validation [17/4, 28/4), kiểm [01/5, 01/6), mỗi khoảng cách nhau 72 giờ; 7.997 / 1.038 / 3.232 phiếu, trễ 62,1 / 57,4 / 54,5%.

**10. Tài liệu tham khảo**: DOI của bài Sinkron là 10.33395/sinkron.v9i1.14310, không phải 14307.

**11. Khi chèn kết quả**: chỉ chép từ `derived/`; phán quyết và cách viết theo P6; kết luận về cổng là "qua" hoặc "trượt phần offline". Báo cáo nêu một câu: định nghĩa danh sách ngày được đổi sau khi đã đếm hai mốc và trước khi huấn luyện mô hình nào; mốc ngẫu nhiên giữ 56,9%, mốc thứ tự hiện tại từ 50,8% lên 54,8%.

## Phụ lục 2. Nhật ký sửa sau vòng 1

Bản vòng 1: SHA256 `8bb0e7a1c3adf4678ae1b5e9696044cdffde3ad394ac61abd31b6f499ec5422e`. Khi sửa chưa có mô hình nào được huấn luyện. Riêng các mốc đếm được (R0, R1) đã biết trước khi đổi định nghĩa danh sách ngày: mốc ngẫu nhiên tính cùng công thức là 56,9% theo cả hai định nghĩa, nên đổi định nghĩa không làm bài toán dễ hơn; R1 tăng từ 50,8% lên 54,8%. Các ngưỡng 65%, +5, +2 giữ nguyên.

**Theo vòng rà soát kế hoạch**

| Điểm | Sửa | Ở đâu |
|---|---|---|
| 1. Cổng khác báo cáo | Một danh sách năm điều bằng mục 3.4; recall@50 và PR-AUC chỉ báo; thêm NF-05 với sáu địa điểm; ECE trên 3.232 phiếu; p95 "không đo"; trần recall in cả hai cách | D, P6, Phụ lục 1 |
| 2. "Mức đổi" chưa định nghĩa | Chỉ số chính, hạt chính, gốc của từng bước, các ô không in mức đổi; bỏ giả thuyết kiểm định | P1, F |
| 3. `opened_at` hỏng từ G1 | G1 = B1 + B4 + B6 | B4 |
| 4. Ba luật phán quyết | LR dùng accuracy và recall; S-A3 chỉ mô tả; Mishra chỉ dùng M-A1 | P6, C1 |
| 5. Đầu vào khác FR-02 | Chọn (a): đúng 14 trường; cột ngoài danh sách là FAIL ở L6; giá trị thiếu gộp vào UNKNOWN như FR-02 (bản vòng 1: một mức riêng); số phiếu nhóm đang giữ không tính chính phiếu đó, phiếu chưa có nhóm thì bằng 0 | D, G |
| 6a-6g. Bảy tham số | Cột đếm là số nguyên và thứ tự cột; không học lại sau khi chọn ngưỡng; luật bằng điểm; trọng số lớp và hạt; phạm vi L10a (R4 đo trên VAL để không chạm TEST); kiểm tra chạy trước khi chấm TEST; Δ theo bootstrap sự cố | B3, B4, C2, D, F, G |
| 7. Khối M | M-A5 bỏ cả quality_score; thêm bốn dòng khác biệt, viết trung tính | E |
| Nên sửa | Lý do số 51,4% khác: báo cáo lọc bằng ưu tiên cuối và `resolved_at`, đều là giá trị tương lai (thừa 50 phiếu, thiếu 15); giới hạn của T4, U2; U3 dùng `resolved_at`; độ lệch chuẩn 583 và 494; lệnh pre-flight, cache trên ổ D; `FrozenEstimator`; GB sâu 5 và 4; in 116 dự án, 77 cột | D, C1, C3, P5, E, `feasibility/` |

**Theo vòng rà soát báo cáo**

| Điểm | Sửa | Ở đâu |
|---|---|---|
| 1. "Luật hiện tại kém hơn ngẫu nhiên" | Khối R có cùng giới hạn (chỉ xét phiếu mới tới mốc 4 giờ). Giữ thiết kế vì mọi đối thủ xếp cùng một tập; đổi tên R1, nêu phạm vi, cấm câu kết luận đó; mốc ngẫu nhiên tính cùng cách với Precision@50 | D, Phụ lục 1 mục 6-7 |
| 2. Phiếu giải quyết ngay lúc mở | Khối R không bị ảnh hưởng (đã Resolved tại t). F-B5, G3, G4 và S-T3 bị ảnh hưởng: giữ quần thể của bài, nêu giới hạn. Tỉ lệ chung trong báo cáo tính lại đủ mẫu số | B4, C3, D, Phụ lục 1 mục 8 |
| 6. p* và MG1/MG2 | p* chỉ theo công thức, 0,11 với số của báo cáo, không tham gia lập danh sách; MG2 không còn ngưỡng riêng | D, Phụ lục 1 mục 3-4 |
| 7. Ba định nghĩa danh sách | Một định nghĩa, cửa sổ 19:00-19:00 theo ngày làm việc | D, Phụ lục 1 mục 1 |

**Thêm**: Swain và Garza 2023 nêu là công trình liên quan, không tái lập.
