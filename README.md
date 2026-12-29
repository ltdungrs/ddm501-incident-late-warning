# Early warning of IT incidents that will be resolved late

Individual assignment for the course DDM501 (AI in DevOps, DataOps, MLOps). Author: Lê Trung Dũng.

A service desk can look at about 50 incidents a day. Four hours after an incident is opened, can a model pick the ones
that will take more than 72 hours to resolve, better than a simple rule? This repository holds the design report, the
experiments behind it, and replications of three published studies that use the same or similar data.

**Outcome: the model did not beat the simple rule.** On May 2016 data, LightGBM was not shown to be better than a SQL
rule that ranks tickets by the past late rate of their group and subcategory. It failed the deployment gate that was
fixed before training, so the design ships the SQL rule first.

## Tóm tắt tiếng Việt

Bài cá nhân môn DDM501: thiết kế hệ thống cảnh báo sớm phiếu sự cố CNTT có nguy cơ xử lý quá 72 giờ, chấm điểm lúc 4 giờ
sau khi mở. Kho gồm báo cáo, mã thí nghiệm, kết quả thô và phần tái lập ba nghiên cứu đã công bố.

<!-- BEGIN vietnamese -->
Kết quả tháng 5/2016, tỉ lệ trễ thật trong tối đa 50 phiếu được gợi ý mỗi ngày: LightGBM 70,6%, luật SQL 70,2%, chọn ngẫu nhiên 56,9%. Chưa chứng minh được LightGBM hơn luật SQL, nên thiết kế chọn luật SQL cho bản đầu.
<!-- END vietnamese -->

## Results of the assignment's own setting

Data: UCI 498 event log. Training uses incidents opened 1 March to 13 April 2016, selection uses 17 to 27 April, and the
test uses May 2016. May has 22 working-day lists of at most 50 tickets. The test month was scored once.

<!-- BEGIN reference -->
| Method | Precision@50 | 95% interval | Late tickets / picks | Recall@50, pooled |
| --- | --- | --- | --- | --- |
| Random choice (expected value) | 56.9% | 55.2% to 58.7% | - | 35.0% |
| Current order (priority, then oldest), new tickets only | 54.8% | 52.1% to 57.8% | 591 / 1,078 | 33.7% |
| SQL rule: past late rate of the group and subcategory | 70.2% | 67.5% to 73.2% | 757 / 1,078 | 43.2% |
| Logistic regression | 70.7% | 67.9% to 73.2% | 762 / 1,078 | 43.5% |
| LightGBM | 70.6% | 68.3% to 73.8% | 761 / 1,078 | 43.4% |
<!-- END reference -->

<!-- BEGIN difference -->
LightGBM minus SQL rule: **+0.37 points**, 95% interval -1.48 to +2.69. The gate asked for at least +5 points.
<!-- END difference -->

The "current order" row is not a measurement of the desk's present process. It applies the present order only to tickets
that have just reached four hours, while the real queue also holds older tickets.

Deployment gate, fixed before training:

<!-- BEGIN gate -->
| Condition | Measured | Required | Result |
| --- | --- | --- | --- |
| Precision@50 at least 65% | 70.6% | 65.0% | pass |
| Precision@50 at least the SQL rule + 5 points | 70.6% | 75.2% | fail |
| Precision@50 at least logistic regression + 2 points | 70.6% | 72.7% | fail |
| Calibration error (ECE) at most 0.08 | 0.061 | 0.080 | pass |
| Recall@50 of the worst of six locations at least half of the overall value | 31.0% | 21.7% | pass |
| **All five items (offline part of the gate)** |  |  | **fail** |
<!-- END gate -->

## Replications of published studies

The rules for each verdict were written down before any model was trained. "Not reproduced" means that our number falls
outside those rules. It does not show that an article is wrong: articles leave some choices open, we filled those choices
ourselves, and library versions differ.

<!-- BEGIN replication -->
| Study | Model | Metric | Printed | Ours | 95% interval | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Fatimah et al. 2025 | XGBoost | F1 | 0.957 | 0.925 | 0.855 to 0.974 | approximately reproduced |
|  |  | recall | 0.971 | 0.899 | 0.796 to 0.974 |  |
|  | Decision tree | F1 | 0.195 | 0.212 | 0.144 to 0.284 | approximately reproduced |
|  |  | recall | 0.884 | 0.797 | 0.679 to 0.897 |  |
|  | Random forest | F1 | 0.496 | 0.650 | 0.529 to 0.747 | not reproduced |
|  |  | recall | 0.841 | 0.754 | 0.632 to 0.861 |  |
|  | Logistic regression | accuracy | 0.691 | 0.694 | 0.686 to 0.701 | approximately reproduced |
|  |  | recall | 0.565 | 0.638 | 0.467 to 0.776 |  |
| Caturkusuma et al. 2025 | Random forest | MAE, hours | 14.33 | 13.60 | 11.81 to 15.61 | reproduced |
|  |  | RMSE, hours | 69.80 | 70.24 | 52.91 to 88.73 |  |
|  |  | R2 | 0.980 | 0.985 | 0.978 to 0.991 |  |
| Mishra et al. 2026, from the published package | Random forest | accuracy | 0.827 | 0.829 | 0.821 to 0.837 | reproduced |
|  |  | ROC AUC | 0.914 | 0.914 | 0.908 to 0.920 |  |
<!-- END replication -->

- Fatimah, Tania and Meiriza 2025, *JOISIE* 9(1), https://doi.org/10.35145/joisie.v9i1.4943
- Caturkusuma et al. 2025, *Sinkron* 9(1), https://doi.org/10.33395/sinkron.v9i1.14310
- Mishra et al. 2026, *PLoS ONE*, https://doi.org/10.1371/journal.pone.0340167. We used the authors' published package,
  whose data and settings differ from the article in several places (section E of the protocol).

The scores depend on how the data are split and on which columns are allowed:

<!-- BEGIN changes -->
| Setting | Variant | Metric | Value |
| --- | --- | --- | --- |
| Fatimah setting, XGBoost | Split by log row | ROC AUC | 0.9997 |
|  | Split by incident instead | ROC AUC | 0.9244 |
| Caturkusuma setting, random forest | As described | MAE, hours | 13.6 |
|  | Without columns known only after the incident ends | MAE, hours | 148.6 |
|  | Assignment's inputs and tickets, split by time | MAE, hours | 259.7 |
|  | Same tickets, always guessing the median | MAE, hours | 250.3 |
| Mishra package, random forest | As in the package | ROC AUC | 0.914 |
|  | Split by build | ROC AUC | 0.840 |
|  | Split by time | ROC AUC | 0.668 |
<!-- END changes -->

## Limits

- One public data set from 2016 and one test month. The result may not carry over to another service desk.
- Lists are scored when they close at 19:00. A person who looks at noon sees fewer tickets, so live results may be lower.
- Nothing was deployed. Response time was not measured, and there is no evidence yet that warnings reduce lateness.
- The Fatimah setting has only 57 incidents in the rare class, so its intervals are wide.
- When that setting is split by incident, one check stays unexplained: with shuffled labels the AUC averaged 0.606,
  just above the 0.60 limit set in advance.
- The verdicts use seed 42 and 6 threads. For Fatimah and for Caturkusuma, other thread counts or seeds can move the verdict by one step.
- Some variants leave out 1,556 incidents with no resolution time, which makes their late rates too high.

## Contents

```
.
├── 02_experiments/
│   ├── protocol_lock.md     plan, thresholds and verdict rules, fixed before training (Vietnamese)
│   ├── RUN_LOG.md           what was run, incidents, deviations (Vietnamese)
│   ├── requirements.txt     pinned packages
│   ├── scripts/             experiment code
│   ├── feasibility/         counts made before the plan was fixed
│   └── raw/                 results, predictions, logs, SHA256SUMS
├── 03_derived/              metrics.json, tables, figures, SHA256SUMS
├── report/                  report source and PDF (Vietnamese), and the scripts behind its numbers
├── tools/                   README tables, comparison of two result folders
├── PACKAGE_NOTES.md         how this public copy differs from the working copy
└── THIRD_PARTY_NOTICES.md   data sources and licences
```

## Check the saved results (a few minutes)

Python 3.11.9. The commands use Git Bash on Windows; on Linux and macOS use `.venv/bin/python`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r 02_experiments/requirements.txt
(cd 02_experiments && sha256sum -c PROTOCOL_SHA256.txt)
(cd 02_experiments/raw && sha256sum -c --quiet SHA256SUMS)
(cd 03_derived && sha256sum -c --quiet SHA256SUMS)
.venv/Scripts/python 02_experiments/scripts/test_common.py
cp -r 03_derived published_derived
.venv/Scripts/python 02_experiments/scripts/50_collect.py
.venv/Scripts/python tools/verify_derived.py published_derived 03_derived
```

Check the checksums first: `50_collect.py` writes a new time stamp into `metrics.json`. The workflow in
`.github/workflows/checks.yml` is set up to run the same steps on Ubuntu 24.04.

## Run everything again (20 to 27 minutes on a 6-core laptop)

This downloads about 12 MB and needs about 2 GB of disk. The download is checked against known SHA256 values.

```
cp -r 03_derived published_derived        # skip if it exists
cd 02_experiments
mv raw raw_original && mkdir raw
for s in 00_setup 30_reference 10_fatimah 20_sinkron 40_mishra 50_collect; do ../.venv/Scripts/python scripts/$s.py || break; done
cd ..
.venv/Scripts/python tools/verify_derived.py published_derived 03_derived
```

The full run was tested on Windows 11 only, where every number came out the same. Other systems may give slightly
different model scores. The checks of the saved results were also run on Linux.

## Licence

Code: MIT (`LICENSE`). Result files derived from UCI 498: CC BY 4.0, with attribution as in `THIRD_PARTY_NOTICES.md`.
The text of the report is not covered by the code licence.
