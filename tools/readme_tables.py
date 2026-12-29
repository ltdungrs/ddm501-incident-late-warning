"""Fill the generated blocks of README.md from 03_derived. Usage: python tools/readme_tables.py [--check]

Our numbers come from metrics.json; the printed numbers of the articles come from table_published_vs_ours.csv.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "03_derived"
M = json.loads((D / "metrics.json").read_text(encoding="utf-8"))["metrics"]
PUB = {r["metrics_id"]: r for r in csv.DictReader((D / "table_published_vs_ours.csv").open(encoding="utf-8"))}
GATE = list(csv.DictReader((D / "table_gate.csv").open(encoding="utf-8")))
VERDICT = {"tái lập được": "reproduced", "tái lập gần đúng": "approximately reproduced",
           "không tái lập được": "not reproduced"}


def v(mid):
    return M[mid]["value"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def ci(mid, f):
    c = M[mid].get("ci95")
    return f"{f(c[0])} to {f(c[1])}" if c else "-"


def table(head, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def reference():
    names = {"R0": "Random choice (expected value)", "R1": "Current order (priority, then oldest), new tickets only",
             "R2": "SQL rule: past late rate of the group and subcategory", "R3": "Logistic regression", "R4": "LightGBM"}
    rows = []
    for k, n in names.items():
        p = f"R.{k}.precision_at_50"
        hits = "-" if k == "R0" else f"{M[p]['numerator']:,.0f} / {M[p]['denominator']:,.0f}"
        rows.append([n, pct(v(p)), ci(p, pct), hits, pct(v(f"R.{k}.recall_at_50_pooled"))])
    return table(["Method", "Precision@50", "95% interval", "Late tickets / picks", "Recall@50, pooled"], rows)


def difference():
    d = M["R.delta_precision_at_50.R4_minus_R2"]
    lo, hi = d["ci95"]
    return (f"LightGBM minus SQL rule: **{100 * d['value']:+.2f} points**, 95% interval {100 * lo:+.2f} to {100 * hi:+.2f}. "
            "The gate asked for at least +5 points.")


def gate():
    text = {"1": "Precision@50 at least 65%", "2": "Precision@50 at least the SQL rule + 5 points",
            "3": "Precision@50 at least logistic regression + 2 points", "4": "Calibration error (ECE) at most 0.08",
            "5": "Recall@50 of the worst of six locations at least half of the overall value"}
    rows = []
    for r in GATE:
        if r["item"] in text:
            f = (lambda x: f"{float(x):.3f}") if r["item"] == "4" else (lambda x: pct(float(x)))
            rows.append([text[r["item"]], f(r["value"]), f(r["required"]), v(f"R.gate.{r['item']}")])
    rows.append(["**All five items (offline part of the gate)**", "", "", f"**{v('R.gate.offline')}**"])
    return table(["Condition", "Measured", "Required", "Result"], rows)


def replication():
    want = [("Fatimah et al. 2025", "XGBoost", "F.A1.XGB.verdict", [("F1", "F.A1-s42.XGB.f1"), ("recall", "F.A1-s42.XGB.recall")]),
            ("", "Decision tree", "F.A1.DT.verdict", [("F1", "F.A1-s42.DT.f1"), ("recall", "F.A1-s42.DT.recall")]),
            ("", "Random forest", "F.A1.RF.verdict", [("F1", "F.A1-s42.RF.f1"), ("recall", "F.A1-s42.RF.recall")]),
            ("", "Logistic regression", "F.A1.LR.verdict", [("accuracy", "F.A1-s42.LR.accuracy"), ("recall", "F.A1-s42.LR.recall")]),
            ("Caturkusuma et al. 2025", "Random forest", "S.A1.verdict", [("MAE, hours", "S.A1.mae"), ("RMSE, hours", "S.A1.rmse"), ("R2", "S.A1.r2")]),
            ("Mishra et al. 2026, from the published package", "Random forest", "M.A1.verdict", [("accuracy", "M.A1.RF.accuracy"), ("ROC AUC", "M.A1.RF.auc_prob")])]
    rows = []
    for study, model, verdict, metrics in want:
        for i, (name, mid) in enumerate(metrics):
            d = 2 if "hours" in name else 3
            f = lambda x, d=d: f"{x:.{d}f}"
            rows.append([study if i == 0 else "", model if i == 0 else "", name, f(float(PUB[mid]["published"])), f(v(mid)), ci(mid, f),
                         VERDICT[v(verdict)] if i == 0 else ""])
    return table(["Study", "Model", "Metric", "Printed", "Ours", "95% interval", "Verdict"], rows)


def changes():
    f4, f3, f1 = (lambda x: f"{x:.4f}"), (lambda x: f"{x:.3f}"), (lambda x: f"{x:.1f}")
    rows = [["Fatimah setting, XGBoost", "Split by log row", "ROC AUC", f4(v("F.C0-s42.XGB.auc_prob"))],
            ["", "Split by incident instead", "ROC AUC", f4(v("F.B1-s42.XGB.auc_prob"))],
            ["Caturkusuma setting, random forest", "As described", "MAE, hours", f1(v("S.A1.mae"))],
            ["", "Without columns known only after the incident ends", "MAE, hours", f1(v("S.T2.mae"))],
            ["", "Assignment's inputs and tickets, split by time", "MAE, hours", f1(v("S.U3.mae"))],
            ["", "Same tickets, always guessing the median", "MAE, hours", f1(v("S.U3.median_baseline_mae"))],
            ["Mishra package, random forest", "As in the package", "ROC AUC", f3(v("M.A1.RF.auc_prob"))],
            ["", "Split by build", "ROC AUC", f3(v("M.B1.RF.auc_prob"))],
            ["", "Split by time", "ROC AUC", f3(v("M.B2.RF.auc_prob"))]]
    return table(["Setting", "Variant", "Metric", "Value"], rows)


def vietnamese():
    s = lambda x: pct(x).replace(".", ",")
    return (f"Kết quả tháng 5/2016, tỉ lệ trễ thật trong tối đa 50 phiếu được gợi ý mỗi ngày: LightGBM {s(v('R.R4.precision_at_50'))}, "
            f"luật SQL {s(v('R.R2.precision_at_50'))}, chọn ngẫu nhiên {s(v('R.R0.precision_at_50'))}. "
            "Chưa chứng minh được LightGBM hơn luật SQL, nên thiết kế chọn luật SQL cho bản đầu.")


def main():
    path = ROOT / "README.md"
    old = path.read_text(encoding="utf-8")
    new = old
    for f in (reference, difference, gate, replication, changes, vietnamese):
        pattern = rf"(<!-- BEGIN {f.__name__} -->\n).*?(<!-- END {f.__name__} -->)"
        new, n = re.subn(pattern, lambda m, f=f: m.group(1) + f() + "\n" + m.group(2), new, flags=re.S)
        assert n == 1, f.__name__
    if "--check" in sys.argv:
        print("README tables match" if new == old else "README tables differ from 03_derived")
        sys.exit(new != old)
    path.write_text(new, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
