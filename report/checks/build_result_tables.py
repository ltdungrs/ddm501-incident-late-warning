"""Emit the numbers and tables of report section 3.5 from 03_derived only (no hand-copied values).
Usage (from report/): python checks/build_result_tables.py > checks/build_result_tables_stdout.txt
Writes res_values.tex (\\V{key} macros) and res_tab_*.tex.  Every printed line is key = value <- source.
"""
import csv, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
D = HERE.parent / "03_derived"
M = json.loads((D / "metrics.json").read_text(encoding="utf-8"))["metrics"]


def rows(name):
    return list(csv.DictReader((D / name).open(encoding="utf-8")))


PUB, ABL, CHK = rows("table_published_vs_ours.csv"), rows("table_ablation.csv"), rows("table_checks.csv")
REF, GATE, IMB = rows("table_reference.csv"), rows("table_gate.csv"), rows("table_imbalance.csv")
VALUES = {}


def vn(x, d=3):
    s = f"{float(x):,.{d}f}"
    return s.replace(",", " ").replace(".", ",").replace(" ", ".")


def pct(x, d=1):
    return vn(100 * float(x), d)


def put(key, text, src):
    VALUES[key] = text
    print(f"{key} = {text}  <- {src}")


def m(key, mid, d=3, f=vn, field="value"):
    v = M[mid][field]
    put(key, f(v, d), f"metrics.json#{mid}")


def row(table, **kw):
    hit = [r for r in table if all(r[k] == v for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]


# ---- block F
for model in ("XGB", "DT", "RF", "LR"):
    m(f"f-{model}-f1", f"F.A1-s42.{model}.f1")
m("f-XGB-p", "F.A1-s42.XGB.precision")
m("f-XGB-r", "F.A1-s42.XGB.recall")
m("f-maj", "F.A1-s42.XGB.majority_baseline_accuracy", 4)
for run, tag in (("C0", "c0"), ("B1", "b1"), ("G4", "g4")):
    if run != "G4":
        m(f"f-{tag}-f1", f"F.{run}-s42.XGB.f1")
    m(f"f-{tag}-auc", f"F.{run}-s42.XGB.valthr.auc_prob" if run == "G4" else f"F.{run}-s42.XGB.auc_prob", 3)
b1 = row(ABL, block="F", run="B1", model="XGB")
put("f-b1-lo", vn(b1["auc_prob_seed_min"]), "table_ablation.csv F/B1/XGB seed min")
put("f-b1-hi", vn(b1["auc_prob_seed_max"]), "table_ablation.csv F/B1/XGB seed max")
b1l = row(ABL, block="F", run="B1", model="LR")
put("f-b1lr-lo", vn(b1l["auc_prob_seed_min"]), "table_ablation.csv F/B1/LR seed min")
put("f-b1lr-hi", vn(b1l["auc_prob_seed_max"]), "table_ablation.csv F/B1/LR seed max")
l1 = [r for r in rows("checks.csv") if r["run_id"] == "F-C0-s42" and r["check_id"] == "L1"]
put("f-shared", vn(l1[0]["value"], 0), "checks.csv F-C0-s42 L1")
m("f-c0-perm", "checks.F-C0-s42/XGB.L10b")
m("f-b1-perm-xgb", "checks.F-B1-s42/XGB.L10b")
m("f-b1-perm-lr", "checks.F-B1-s42/LR.L10b")

# ---- block S
m("s-mae", "S.A1.mae", 2)
m("s-rmse", "S.A1.rmse", 2)
m("s-r2", "S.A1.r2", 4)
m("s-mae-lo", "S.A1.mae.seed_min", 1)
m("s-mae-hi", "S.A1.mae.seed_max", 1)
m("s-arith", "S.A1.arithmetic_mae", 2)
m("s-med", "S.A1.median_baseline_mae", 1)
m("s-t2", "S.T2.mae", 1)
m("s-t2r2", "S.T2.r2", 2)
m("s-u3", "S.U3.mae", 1)
m("s-u3med", "S.U3.median_baseline_mae", 1)

# ---- block M
for run, tag in (("A1", "a1"), ("B1", "b1"), ("B2", "b2")):
    m(f"m-{tag}-acc", f"M.{run}.RF.accuracy", 4 if run == "A1" else 3)
    m(f"m-{tag}-auc", f"M.{run}.RF.auc_prob", 4 if run == "A1" else 3)
m("m-a1-f1", "M.A1.RF.f1")
m("m-a1-pre", "M.A1.RF.precision")
m("m-a3-acc", "M.A3.RF.accuracy", 0)
put("m-b2-maj", vn(row(ABL, block="M", run="B2")["majority_baseline_accuracy"]), "table_ablation.csv M/B2 majority")

# ---- block R
NAMES = {"R0": "Chọn ngẫu nhiên (kỳ vọng)", "R1": "Thứ tự hiện tại, chỉ áp trên phiếu mới tới mốc 4 giờ",
         "R2": "Luật SQL (tỉ lệ trễ theo nhóm, loại con)", "R3": "Hồi quy logistic", "R4": "LightGBM"}
ref = {r["method"]: r for r in REF if r["precision_at_50"]}   # skip rows that are not rankings
for k, r in ref.items():
    put(f"{k}-p", pct(r["precision_at_50"]), f"table_reference.csv {k}")
    put(f"{k}-hits", vn(r["hits"], 0), f"table_reference.csv {k}")
for k in ("R2", "R4"):
    put(f"{k}-rec", pct(ref[k]["recall_at_50_day_mean"]), f"table_reference.csv {k}")
    put(f"{k}-prauc", vn(ref[k]["pr_auc_late"]), f"table_reference.csv {k}")
    put(f"{k}-ece", vn(ref[k]["ece"]), f"table_reference.csv {k}")
put("R4-daylo", pct(ref["R4"]["ci_day_lo"]), "table_reference.csv R4")
put("R4-dayhi", pct(ref["R4"]["ci_day_hi"]), "table_reference.csv R4")
put("R4-lo", pct(ref["R4"]["ci_lo"]), "table_reference.csv R4")
put("R4-hi", pct(ref["R4"]["ci_hi"]), "table_reference.csv R4")
m("delta", "R.delta_precision_at_50.R4_minus_R2", 2, pct)
put("delta-lo", pct(M["R.delta_precision_at_50.R4_minus_R2"]["ci95"][0], 2).replace("-", "$-$"), "metrics.json ci95")
put("delta-hi", pct(M["R.delta_precision_at_50.R4_minus_R2"]["ci95"][1], 2), "metrics.json ci95")
m("ece-before", "R.R4_none.ece_before_platt")
m("ece-after", "R.R4_none.ece_after_platt")
locs = [M[k]["value"] for k in M if k.startswith("R.R4.recall_at_50.Location_")]
put("loc-min", vn(min(locs)), "metrics.json R.R4.recall_at_50.Location_* min")
put("loc-thr", vn(row(GATE, item="5")["required"]), "table_gate.csv item 5")
r_imb = [r for r in IMB if r["setting"] == "R" and r["model"] in ("LR", "LightGBM")]   # baseline row not printed
aucs = [float(r["auc_prob"]) for r in r_imb if r["model"] == "LightGBM"]
put("imb-auc-lo", vn(min(aucs)), "table_imbalance.csv R/LightGBM")
put("imb-auc-hi", vn(max(aucs)), "table_imbalance.csv R/LightGBM")
m("f-b7-lr-f1", "F.B7-s42.LR.f1", 0)
put("f-share1", pct(row(ABL, block="F", run="C0", model="XGB")["test_share_class1"], 2), "table_ablation.csv F/C0 share")

def table(name, label, caption, spec, head, body, note="", place="!htbp"):
    t = [r"\begin{table}[%s]" % place, r"\caption{%s}\label{tab:%s}" % (caption, label), r"\small\centering",
         r"\begin{tabularx}{\linewidth}{%s}" % spec, r"\toprule", head + r"\\", r"\midrule"]
    t += [b + r"\\" for b in body] + [r"\bottomrule", r"\end{tabularx}"]
    if note:
        t.append(r"\par\smallskip{\footnotesize\raggedright %s\par}" % note)
    t.append(r"\end{table}")
    (HERE / f"res_tab_{name}.tex").write_text("\n".join(t) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote res_tab_{name}.tex ({len(body)} rows)")


def pub(study, model, metric):
    r = [r for r in PUB if r["study"].startswith(study) and r["model"] == model and r["metric"] == metric and r["primary"] == "True"]
    assert len(r) == 1, (study, model, metric)
    return r[0]


body = []
for study, label, model, mlabel, metric, mname, d in (
        ("Fatimah", "Fatimah", "XGB", "XGBoost", "precision", "precision", 3),
        ("Fatimah", "", "XGB", "XGBoost", "recall", "recall", 3),
        ("Fatimah", "", "XGB", "XGBoost", "f1", "F1", 3),
        ("Fatimah", "", "DT", "Cây quyết định", "f1", "F1", 3),
        ("Fatimah", "", "RF", "Random Forest", "f1", "F1", 3),
        ("Fatimah", "", "LR", "Hồi quy logistic", "f1", "F1", 3),
        ("Caturkusuma", "Caturkusuma", "RandomForestRegressor", "Random Forest", "mae", "MAE (giờ)", 2),
        ("Caturkusuma", "", "RandomForestRegressor", "Random Forest", "rmse", "RMSE (giờ)", 2),
        ("Caturkusuma", "", "RandomForestRegressor", "Random Forest", "r2", "$R^2$", 4),
        ("Mishra", "Mishra (từ gói)", "RF", "Random Forest", "accuracy", "accuracy", 4),
        ("Mishra", "", "RF", "Random Forest", "auc_prob", "ROC AUC", 4),
        ("Mishra", "", "RF", "Random Forest", "f1", "F1", 3),
        ("Mishra", "", "RF", "Random Forest", "precision", "precision", 3)):
    r = pub(study, model, metric)
    verdict = r["verdict"] if r["verdict"] != "descriptive" else "chỉ mô tả"
    printed = {("Caturkusuma", "rmse"): 1, ("Caturkusuma", "r2"): 2}.get((study, metric), d)      # decimals as in the paper
    if study == "Fatimah" and model == "RF":          # say why the locked rule rejects this one
        gap = float(r["ours"]) - float(r["published"])
        assert verdict == "không tái lập được" and gap > 0.15
        verdict += f": F1 của ta ({vn(r['ours'])}) cao hơn số in ({vn(r['published'])}) quá 0,15"
        put("f-RF-f1-pub", vn(r["published"]), "table_published_vs_ours.csv Fatimah RF f1, printed")
    body.append(f"{label} & {mlabel}, {mname} & {vn(r['published'], printed)} & {vn(r['ours'], d)} & {verdict}")
table("rep", "rep", "Số đã in và số chạy lại (biến thể chính, hạt 42)",
      r"L{2.8cm} Y r r L{3.6cm}",
      r"\hdr{Bài} & \hdr{Mô hình, chỉ số} & \hdr{Đã in} & \hdr{Chạy lại} & \hdr{Phán quyết (luật khoá trước)}", body, place="H")

# clean-up ladder
g = lambda b, run, model: row(ABL, block=b, run=run, model=model)
body = [
    rf"Fatimah, XGBoost & Làm theo bài, chia theo dòng & F1 {VALUES['f-c0-f1']}; AUC {VALUES['f-c0-auc']}",
    rf" & Chỉ đổi: chia theo sự cố & F1 {VALUES['f-b1-f1']}; AUC {VALUES['f-b1-auc']} ({VALUES['f-b1-lo']}--{VALUES['f-b1-hi']} qua 5 hạt)",
    rf" & Cộng dồn các sửa đổi, chia theo thời gian, nhãn 72 giờ (G4; còn trượt L2, L5) & AUC {VALUES['f-g4-auc']}; tỉ lệ trễ ở tập kiểm {pct(g('F','G4','XGB')['test_share_class1'])}\%",
    rf"Caturkusuma, Random Forest & Làm theo bài & MAE {VALUES['s-mae']} giờ",
    rf" & Phép trừ hai mốc giờ, không học & MAE {VALUES['s-arith']} giờ",
    rf" & Bỏ mọi cột chỉ có sau khi sự cố xong & MAE {VALUES['s-t2']} giờ, $R^2$ {VALUES['s-t2r2']} (đoán trung vị {VALUES['s-med']})",
    rf" & 14 đầu vào và quần thể của bài này, chia theo thời gian & MAE {VALUES['s-u3']} giờ (đoán trung vị {VALUES['s-u3med']})",
    rf"Mishra, Random Forest & Chạy lại từ gói, chia theo dòng & accuracy {VALUES['m-a1-acc']}; AUC {VALUES['m-a1-auc']}",
    rf" & Chia theo build & accuracy {VALUES['m-b1-acc']}; AUC {VALUES['m-b1-auc']}",
    rf" & Chia theo thời gian & accuracy {VALUES['m-b2-acc']}; AUC {VALUES['m-b2-auc']} (đoán lớp đa số {VALUES['m-b2-maj']})",
]
table("ladder", "ladder", "Điểm còn lại khi sửa cách chia, cột đầu vào và nhãn", r"L{3.0cm} Y L{5.4cm}",
      r"\hdr{Bài} & \hdr{Thiết lập} & \hdr{Điểm}", body,
      "G4 loại 1.556 sự cố thiếu \\code{resolved\\_at} (theo bước bỏ dòng của bài; phần lớn được giải quyết ngay lúc mở), "
      "nên tỉ lệ trễ ở đó cao hơn thực tế.", place="H")

# leakage checks
runs = [("F-C0-s42", "F theo bài"), ("F-B1-s42", "F chia sự cố"), ("F-G4-s42", "F G4"), ("S-A1-s42", "S theo bài"),
        ("S-U3-s42", "S sạch"), ("M-A1-s42", "M theo gói"), ("M-B3-s42", "M sạch"), ("R", "Bài này")]
CHECKS = [("L1", "Cùng sự cố/build ở hai phía"), ("L2", "Dòng kiểm trùng hệt dòng học"), ("L3", "Gần trùng giữa hai phía"),
          ("L4", "Nhãn học biết sau giờ dự đoán của tập kiểm"),
          ("L5", "Đáp án đã biết tại giờ của dòng kiểm"), ("L6", "Đặc trưng chỉ có sau giờ dự đoán"), ("L7", "Tiền xử lý nhìn thấy tập kiểm"),
          ("L8", "Lấy mẫu lại ngoài phần học"), ("L9", "Một đặc trưng đơn lẻ đoán quá đúng"),
          ("L10a", "Xáo nhãn phần học mà AUC vẫn lệch 0,5"), ("L10b", "Xáo nhãn giữa sự cố mà AUC vẫn cao"),
          ("L11", "Còn giá trị thiếu sau xử lý"), ("L12", "Giá trị ở tập kiểm chưa có ở phần học"),
          ("L13", "Tập kiểm chấm hơn một lần"), ("L14", "Chênh PR-AUC học trừ kiểm quá 0,10")]
chk = {r["run"]: r for r in CHK}
RAWCHK = rows("checks.csv")


def run_check(run_id, check_id):
    r = [r for r in RAWCHK if r["run_id"] == run_id and r["check_id"] == check_id]
    assert len(r) == 1 and r[0]["status"] == "WARN", (run_id, check_id)
    print(f"check {run_id} {check_id} = {r[0]['value']}  <- checks.csv")
    return float(r[0]["value"])
WORD = {"PASS": "đạt", "FAIL": r"\textbf{trượt}", "WARN": "lưu ý", "NA": "--"}
body = [f"{cid} {name} & " + " & ".join(WORD[chk[run][cid]] for run, _ in runs) for cid, name in CHECKS]
table("checks", "checks", "Kiểm tự động giữa phần học và phần kiểm (\\emph{trượt}: phát hiện vi phạm; \\emph{lưu ý}: chỉ cảnh báo)",
      "Y " + "c " * len(runs),
      r"\hdr{Phép kiểm} & " + " & ".join(r"\rotatebox{90}{\hdr{%s}}" % n for _, n in runs), body,
      "F, S, M là ba bài; ``--'' là không áp dụng hoặc không chạy. Ba lần chạy buộc phải đạt L1, L4--L8, L11: S sạch, M sạch và lần chạy của bài này. "
      f"Ở lần chạy của bài này: L3 lưu ý vì {pct(run_check('R', 'L3'))}\\% dòng kiểm trùng một dòng học của sự cố \\emph{{khác}} sau khi bỏ cột đếm và giờ; "
      f"L14 lưu ý vì PR-AUC phần học của LightGBM cao hơn phần kiểm {vn(run_check('R/R4_none', 'L14'), 3)} (hồi quy logistic và luật SQL không vượt ngưỡng).")

# imbalance
keys = {("LR", "không xử lý"): "R3_none", ("LR", "trọng số lớp"): "R3_weight", ("LR", "RandomOverSampler"): "R3_ros",
        ("LightGBM", "không xử lý"): "R4_none", ("LightGBM", "trọng số lớp"): "R4_weight", ("LightGBM", "RandomOverSampler"): "R4_ros"}
have_p50 = all(f"R.{k}.precision_at_50" in M for k in keys.values())
assert have_p50
best = max(keys.values(), key=lambda k: M[f"R.{k}.precision_at_50"]["value"])
put("p50max", pct(M[f"R.{best}.precision_at_50"]["value"]), f"metrics.json#R.{best}.precision_at_50 (max of six)")
put("p50max-name", {"R3_none": "hồi quy logistic, không xử lý", "R3_weight": "hồi quy logistic, trọng số lớp",
                    "R3_ros": "hồi quy logistic, RandomOverSampler", "R4_none": "LightGBM, không xử lý",
                    "R4_weight": "LightGBM, trọng số lớp", "R4_ros": "LightGBM, RandomOverSampler"}[best], "name of that setting")
body = []
for r in r_imb:
    k = keys[(r["model"], r["handling"])]
    mlabel = "Hồi quy logistic" if r["model"] == "LR" else r["model"]
    line = (f"{mlabel} & {r['handling']}{' (được chọn)' if r['chosen_on_validation'] == 'True' else ''} & "
            f"{vn(r['auc_prob'])} & {vn(r['pr_auc_late'])} & {vn(r['ece_after'])}")
    if have_p50:
        line += f" & {pct(M[f'R.{k}.precision_at_50']['value'])}\\%"
    body.append(line)
head = r"\hdr{Mô hình} & \hdr{Xử lý lệch lớp} & \hdr{AUC} & \hdr{PR-AUC lớp trễ} & \hdr{ECE}"
spec = r"L{3.2cm} Y r r r"
if have_p50:
    head += r" & \hdr{Precision@50}"
    spec += " r"
table("imb", "imb", "Ba cách xử lý lệch lớp, tập kiểm tháng 5", spec, head, body,
      "Lấy mẫu lại chỉ trong phần học; validation và kiểm giữ tỉ lệ gốc. ECE đo sau hiệu chỉnh Platt. "
      "Bốn cấu hình không được validation chọn chỉ để mô tả.")

# ---- report versions of tab_02 and tab_06 (cells taken from 03_derived, labels translated here)
def body_of(texname):
    s = (D / texname).read_text(encoding="utf-8")
    s = s[s.index("\\midrule") + len("\\midrule"):s.index("\\bottomrule")]
    return [[c.strip() for c in line.strip()[:-2].split("&")] for line in s.strip().splitlines()]


def wide(name, label, caption, spec, head, lines, size=r"\scriptsize", place="!htbp"):
    t = [r"\begin{table}[%s]" % place, r"\caption{%s}\label{tab:%s}" % (caption, label), size + r"\centering",
         r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{%s}" % spec, r"\toprule",     # real font size, no shrinking
         head + r"\\", r"\midrule"] + [x + r"\\" for x in lines] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / f"res_tab_{name}.tex").write_text("\n".join(t) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote res_tab_{name}.tex ({len(lines)} rows) <- 03_derived")


us = r"\_\allowbreak{}"
CHANGE = {
    "gốc (A2, hạt 42)": "gốc: làm theo bài (hạt 42)", "chia theo sự cố": "chia theo sự cố",
    "chia theo thời gian": "chia theo thời gian", f"bỏ closed{us}code": r"bỏ cột \code{closed\_code} (mã đóng)",
    f"bỏ opened{us}at": r"bỏ cột \code{opened\_at} (giờ mở)", "nhãn trễ 72 giờ": "nhãn trễ 72 giờ",
    "bộ mã hoá chỉ học trên train": "mã hoá biến chữ chỉ học trên phần học",
    "không xử lý lệch lớp": "không xử lý lệch lớp", "trọng số lớp": "trọng số lớp",
    "B1+B4+B6, ngưỡng trên validation": "gộp B1, B4, B6; ngưỡng chọn trên validation",
    f"G1 bỏ closed{us}code": r"G1, thêm bỏ \code{closed\_code}", "G2, nhãn 72 giờ": "G2, thêm nhãn 72 giờ",
    "G3, chia theo thời gian": "G3, thêm chia theo thời gian",
    "khối R: một dòng mỗi sự cố tại giờ mở + 4": "bài này: mỗi sự cố một dòng, chấm ở giờ mở + 4",
}
MODEL = {"XGB": "XGBoost", "LR": "Logistic", "LightGBM": "LightGBM"}
lines = [" & ".join([c[0], MODEL[c[1]], CHANGE[c[2]]] + c[3:]) for c in body_of("tab_02_ablation_fatimah.tex")]
wide("abl", "abl",
     "Bài Fatimah: đổi từng thứ một (B1--B8), rồi cộng dồn (G1--G4). G5 là mô hình của bài này, khác quần thể nên chỉ đặt cạnh. "
     "AUC tính trên xác suất; KTC: khoảng tin cậy 95\\%; ``5 hạt'': khoảng qua năm cách chia; $\\Delta$AUC: B1--B8 và G1 so với C0, "
     "G2--G4 so với bước ngay trước; MCC: hệ số tương quan Matthews (1 là đúng hoàn toàn, 0 như đoán ngẫu nhiên); "
     "PR-AUC lớp ít: chất lượng xếp hạng lớp hiếm hơn, đọc cùng tỉ lệ ở cột cuối (nhãn lớp: tỉ lệ trong phần kiểm). "
     "B5, G3, G4 dùng nhãn trễ 72 giờ nên PR-AUC của chúng không so được với các dòng khác (lớp ít của G3 là lớp 0, của G4 là lớp 1); "
     "ba bước này đã loại 1.556 sự cố thiếu \\code{resolved\\_at}, nên tỉ lệ trễ cao hơn thực tế. "
     "G1--G4 còn trượt phép kiểm rò rỉ: không phải điểm dự báo.",
     "l l L{4.1cm} l l l r L{1.0cm} l",
     r"\hdr{Mã} & \hdr{Mô hình} & \hdr{Đổi gì} & \hdr{AUC [KTC]} & \hdr{5 hạt} & \hdr{$\Delta$AUC [KTC]} & \hdr{MCC} & \hdr{PR-AUC lớp ít} & \hdr{Lớp ít}",
     lines)

lines = [" & ".join(c) for c in body_of("tab_06_reference.tex")]
wide("ref", "ref",
     "Năm cách xếp hạng trên tập kiểm tháng 5/2016 (22 danh sách ngày, 1.078 lượt chọn). KTC: khoảng tin cậy 95\\%, lấy mẫu lại "
     "theo sự cố trong ngày. ECE: sai số hiệu chỉnh xác suất (luật SQL chưa hiệu chỉnh). Accuracy chỉ mô tả; dòng cuối là mốc "
     "đoán tất cả là trễ. R1 chỉ áp trên phiếu mới tới mốc 4 giờ, \\emph{không} đo quy trình hiện tại.",
     "l L{5.3cm} l L{1.0cm} L{1.1cm} L{1.1cm} l L{1.0cm} L{1.3cm}",
     r"\hdr{Mã} & \hdr{Cách xếp} & \hdr{P@50 [KTC]} & \hdr{Recall gộp} & \hdr{Recall TB ngày} & \hdr{PR-AUC trễ} & \hdr{ECE} & \hdr{P@50 không tính ngày 2/5} & \hdr{Accuracy}",
     lines)

m("s-lc-rmse", "S.A3.validation_rmse.n19927", 1)
a3 = json.loads((HERE.parent / "02_experiments" / "raw" / "S_A3-s42.json").read_text(encoding="utf-8"))
assert a3["train_sizes"][-1] == 19927
folds = a3["validation_rmse_folds"][-1]
assert vn(sum(folds) / len(folds), 1) == VALUES["s-lc-rmse"]
put("s-lc-min", vn(min(folds), 0), "raw/S_A3-s42.json validation_rmse_folds, 19927 rows, min")
put("s-lc-max", vn(max(folds), 0), "raw/S_A3-s42.json validation_rmse_folds, 19927 rows, max")
g1 = row(ABL, block="F", run="G1", model="XGB")
put("f-g1-lo", vn(g1["auc_prob_seed_min"]), "table_ablation.csv F/G1/XGB seed min")
put("f-g1-hi", vn(g1["auc_prob_seed_max"]), "table_ablation.csv F/G1/XGB seed max")
put("sql5", pct(row(GATE, item="2")["required"]), "table_gate.csv item 2 required")

COND = {"1": r"Precision@50 $\ge$ 65\%", "2": r"$\ge$ luật SQL + 5 điểm", "3": r"$\ge$ hồi quy logistic + 2 điểm",
        "4": r"ECE $\le$ 0,08", "5": "Địa điểm thấp nhất đạt một nửa recall@50 gộp chung"}
body = []
for i, name in COND.items():
    r = row(GATE, item=i)
    f = (lambda x: pct(x) + r"\%") if i in "123" else vn
    body.append(f"{i} & {name} & {f(r['value'])} & {f(r['required'])} & {r['result'] if r['result'] == 'đạt' else chr(92) + 'textbf{' + r['result'] + '}'}")
body.append("-- & p95 trong ngân sách & -- & -- & chưa đo")
table("gate", "gate", "Cổng triển khai (ngưỡng khoá trước khi chạy), LightGBM", r"l Y r r l",
      r"\hdr{Điều} & \hdr{Nội dung} & \hdr{Đo được} & \hdr{Yêu cầu} & \hdr{Kết quả}", body)

out = ["% generated by checks/build_result_tables.py -- do not edit",
       r"\newcommand{\V}[1]{\csname v@#1\endcsname}"]
out += [r"\expandafter\def\csname v@%s\endcsname{%s}" % (k, v) for k, v in VALUES.items()]
(HERE / "res_values.tex").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


