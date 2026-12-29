"""Read raw/, compute intervals, changes, verdicts (protocol P6) and the deployment gate; write ../03_derived/:
metrics.json, checks.csv, tables (CSV + LaTeX) and figures (PDF + PNG). No model is trained here."""
import importlib
import shutil

import common as C
import numpy as np
import pandas as pd
import populations as P

report = importlib.import_module("report_outputs")

OUT = C.OUT / "derived" if C.SMOKE else C.DERIVED
RAWREL = "02_experiments/raw/smoke" if C.SMOKE else "02_experiments/raw"


class Metrics:
    def __init__(self):
        self.d = {}

    def add(self, mid, value, source, run_id, formula, num=None, den=None, ci95=None, note=None):
        assert mid not in self.d, mid
        e = {"value": value, "formula": formula, "numerator": num, "denominator": den,
             "source_file": source if source.startswith("03_derived/") else f"{RAWREL}/{source}", "ddof": None,
             "run_id": run_id}
        if ci95 is not None:
            e["ci95"] = ci95
        if note:
            e["note"] = note
        self.d[mid] = e
        return mid


M = Metrics()


def load(prefix):
    runs = {}
    for p in sorted(C.OUT.glob(f"{prefix}_*.json")):
        if p.stem in ("R_selection", "R_results"):
            continue
        runs[p.stem[len(prefix) + 1:]] = C.read_json(p)
    return runs


def preds(prefix, rid):
    return pd.read_csv(C.OUT / f"{prefix}_{rid}_pred.csv.gz")


# ---------------------------------------------------------------- classification runs (F and M)
CLF_FORMULA = {"accuracy": "(tp+tn)/n", "balanced_accuracy": "(tp/(tp+fn)+tn/(tn+fp))/2",
               "precision": "tp_c/(tp_c+fp_c)", "recall": "tp_c/(tp_c+fn_c)", "f1": "2tp_c/(2tp_c+fp_c+fn_c)",
               "auc_prob": "ROC AUC of predicted probabilities", "auc_hard": "ROC AUC of predicted labels",
               "pr_auc_minority": "average precision of the minority class", "mcc": "Matthews correlation"}


def boot_clf(pred, col, thr, seed):
    codes, uniq = pd.factorize(pred.cluster)
    W = C.boot_weights(len(uniq), seed)
    y, p = pred.y.to_numpy().astype(int), pred[col].to_numpy()
    auc, ap1 = C.boot_auc_ap(W, codes, y, p)
    out = C.boot_confusion(W, codes, y, C.predict_at(p, thr).astype(int))
    out["auc_prob"] = auc
    minority = 1 if y.sum() <= len(y) - y.sum() else 0
    out["pr_auc_minority"] = ap1 if minority == 1 else C.boot_auc_ap(W, codes, 1 - y, 1 - p)[1]
    return out, minority


def clf_entry(prefix, rid, run, model, thr_key="test"):
    """Register the metrics of one run/model/threshold; return point values, intervals and bootstrap replicates."""
    res = run["models"][model]
    m = res[thr_key]
    thr = None if thr_key == "test" else res["threshold_from_validation"]
    pred = preds(prefix, rid)
    boot, mino = boot_clf(pred, f"p_{model}", thr, C.BOOT_SEED)
    base = f"{prefix}.{rid}.{model}" + ("" if thr_key == "test" else ".valthr")
    src, run_id = f"{prefix}_{rid}.json", f"{prefix}-{rid}"
    c = m["confusion"]
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    frac = {"accuracy": (tp + tn, m["n"]),
            "precision": (tp, tp + fp) if mino else (tn, tn + fn),
            "recall": (tp, tp + fn) if mino else (tn, tn + fp),
            "f1": (2 * tp, 2 * tp + fp + fn) if mino else (2 * tn, 2 * tn + fn + fp)}
    values = {"accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "mcc": m["mcc"],
              "precision": m["minority"]["precision"], "recall": m["minority"]["recall"], "f1": m["minority"]["f1"],
              "auc_prob": m["auc_prob"], "auc_hard": m["auc_hard"], "pr_auc_minority": m["pr_auc_minority"]}
    bkey = {"precision": f"precision{mino}", "recall": f"recall{mino}", "f1": f"f1_{mino}",
            "balanced_accuracy": "auc_hard"}
    cis, ids = {}, {}
    for k, v in values.items():
        cis[k] = C.ci(boot[bkey.get(k, k)])
        num, den = frac.get(k, (None, None))
        ids[k] = M.add(f"{base}.{k}", v, src, run_id, CLF_FORMULA[k], num, den, cis[k])
    ids["prevalence_minority"] = M.add(f"{base}.prevalence_minority", m["prevalence_minority"], src, run_id,
                                       "n_minority/n", min(m["n_class1"], m["n_class0"]), m["n"])
    ids["majority_baseline_accuracy"] = M.add(f"{base}.majority_baseline_accuracy", m["majority_baseline_accuracy"],
                                              src, run_id, "share of test rows in the training majority class")
    return {"values": values, "ci": cis, "boot": boot, "ids": ids, "m": m, "pred": pred, "minority": mino,
            "thr": thr}


def diff_ci(a_pred, a_col, a_boot, b_pred, b_col, metric="auc_prob"):
    """CI of metric(a) - metric(b): paired when both runs score the same rows, else independent resampling."""
    paired = len(a_pred) == len(b_pred) and np.array_equal(a_pred.row.to_numpy(), b_pred.row.to_numpy())
    codes, uniq = pd.factorize(b_pred.cluster)
    W = C.boot_weights(len(uniq), C.BOOT_SEED if paired else C.BOOT_SEED + 1)
    y = b_pred.y.to_numpy().astype(int)
    auc, _ = C.boot_auc_ap(W, codes, y, b_pred[b_col].to_numpy())
    return C.ci(a_boot - auc), paired


F_CHAIN = [("C0", None, "gốc (A2, hạt 42)"), ("B1", "C0", "chia theo sự cố"), ("B2", "C0", "chia theo thời gian"),
           ("B3", "C0", "bỏ closed_code"), ("B4", "C0", "bỏ opened_at"), ("B5", "C0", "nhãn trễ 72 giờ"),
           ("B6", "C0", "bộ mã hoá chỉ học trên train"), ("B7", "C0", "không xử lý lệch lớp"),
           ("B8", "C0", "trọng số lớp"), ("G1", "C0", "B1+B4+B6, ngưỡng trên validation"),
           ("G2", "G1", "G1 bỏ closed_code"), ("G3", "G2", "G2, nhãn 72 giờ"), ("G4", "G3", "G3, chia theo thời gian")]
NO_DELTA_OTHER = {"B5", "G3"}   # label changes: only auc_prob is differenced


def ablation_F(F):
    rows, cache = [], {}
    for code, base, label in F_CHAIN:
        rid = f"{code}-s42"
        if rid not in F:
            continue
        run = F[rid]
        for model in ("XGB", "LR"):
            key = "test_at_val_threshold" if code.startswith("G") else "test"
            e = clf_entry("F", rid, run, model, key)
            cache[(code, model)] = e
            seeds = [F[r]["models"][model]["test"]["auc_prob"] for r in F if r.startswith(f"{code}-s")]
            row = {"run": code, "model": model, "change": label, "compared_with": base or "",
                   "class1": run["positive_class"], "minority_class": e["minority"],
                   "test_share_class1": run["counts"]["test"]["share_class1"],
                   "test_n": run["counts"]["test"]["n"], "auc_prob": e["values"]["auc_prob"],
                   "auc_prob_lo": e["ci"]["auc_prob"][0], "auc_prob_hi": e["ci"]["auc_prob"][1],
                   "seeds": len(seeds), "auc_prob_seed_min": min(seeds), "auc_prob_seed_max": max(seeds),
                   "delta_auc_prob": None, "delta_lo": None, "delta_hi": None, "paired": "", "metrics_id":
                   e["ids"]["auc_prob"]}
            if base:
                b = cache[(base, model)]
                d = e["values"]["auc_prob"] - b["values"]["auc_prob"]
                lohi, paired = diff_ci(e["pred"], f"p_{model}", e["boot"]["auc_prob"], b["pred"], f"p_{model}")
                M.add(f"F.{code}.{model}.delta_auc_prob", d, f"F_{rid}.json", f"F-{rid}",
                      f"auc_prob(F-{rid}) - auc_prob(F-{base}-s42)", ci95=lohi,
                      note="paired bootstrap" if paired else "unpaired bootstrap (different test rows)")
                row.update(delta_auc_prob=d, delta_lo=lohi[0], delta_hi=lohi[1], paired="yes" if paired else "no",
                           metrics_id=f"F.{code}.{model}.delta_auc_prob")
            for k in ("accuracy", "majority_baseline_accuracy", "balanced_accuracy", "mcc", "precision", "recall",
                      "f1", "auc_hard", "pr_auc_minority", "prevalence_minority"):
                row[k] = e["values"].get(k, e["m"].get(k))
            row["threshold"] = e["m"]["threshold"]
            if code.startswith("G"):
                h = run["models"][model]["test"]
                row.update(f1_at_0_5=h["minority"]["f1"], mcc_at_0_5=h["mcc"])
            else:
                row.update(f1_at_0_5=row["f1"], mcc_at_0_5=row["mcc"])
            g = run["models"][model]["train_minus_test"]
            row["train_minus_test_pr_auc"] = g["pr_auc_minority"]
            row["train_minus_test_balanced_accuracy"] = g["balanced_accuracy"]
            rows.append(row)
    return pd.DataFrame(rows), cache


F_PUBLISHED = {"XGB": dict(accuracy=.9998, auc_hard=.9854, precision=.9437, recall=.9710, f1=.9571),
               "DT": dict(accuracy=.9818, auc_hard=.9331, precision=.1095, recall=.8841, f1=.1949),
               "RF": dict(accuracy=.9957, auc_hard=.9184, precision=.3515, recall=.8406, f1=.4957),
               "LR": dict(accuracy=.6910, auc_hard=.6283, precision=.0045, recall=.5652, f1=.0090)}
YES, NEAR, NO = "tái lập được", "tái lập gần đúng", "không tái lập được"


def verdict_F(model, ours, f1_all):
    pub = F_PUBLISHED[model]
    d = {k: abs(ours[k] - pub[k]) for k in pub}
    if model == "XGB":
        best = ours["f1"] >= max(f1_all.values())
        if d["precision"] <= 0.05 and d["recall"] <= 0.05 and d["accuracy"] <= 0.001 and best:
            return YES
        return NEAR if d["f1"] <= 0.15 and best else NO
    if model in ("DT", "RF"):
        if d["f1"] <= 0.05 and d["recall"] <= 0.05:
            return YES
        return NEAR if d["f1"] <= 0.15 else NO
    if d["accuracy"] <= 0.05 and d["recall"] <= 0.05:
        return YES
    return NEAR if d["accuracy"] <= 0.15 and d["recall"] <= 0.15 else NO


def published_F(F):
    rows = []
    for variant in ("A1", "A2", "A3"):
        rid = f"{variant}-s42"
        if rid not in F:
            continue
        run = F[rid]
        entries = {m: clf_entry("F", rid, run, m) for m in F_PUBLISHED}
        f1_all = {m: e["values"]["f1"] for m, e in entries.items()}
        for model, e in entries.items():
            v = verdict_F(model, e["values"], f1_all)
            M.add(f"F.{variant}.{model}.verdict", v, f"F_{rid}.json", f"F-{rid}", "rules of protocol P6")
            seeds = [F[r]["models"][model]["test"] for r in F if r.startswith(f"{variant}-s")]
            for k, pub in F_PUBLISHED[model].items():
                rows.append({"study": "Fatimah et al. 2025", "source": "Table 1, p. 104", "variant": variant,
                             "primary": variant == "A1", "model": model, "metric": k, "published": pub,
                             "ours": e["values"][k], "ci_lo": e["ci"][k][0], "ci_hi": e["ci"][k][1],
                             "difference": e["values"][k] - pub,
                             "seed_min": min(s["minority"].get(k, s.get(k)) if k in ("precision", "recall", "f1")
                                             else s[k] for s in seeds),
                             "seed_max": max(s["minority"].get(k, s.get(k)) if k in ("precision", "recall", "f1")
                                             else s[k] for s in seeds),
                             "verdict": v, "metrics_id": e["ids"][k]})
            rows.append({"study": "Fatimah et al. 2025", "source": "not printed in the paper", "variant": variant,
                         "primary": variant == "A1", "model": model, "metric": "auc_prob", "published": None,
                         "ours": e["values"]["auc_prob"], "ci_lo": e["ci"]["auc_prob"][0],
                         "ci_hi": e["ci"]["auc_prob"][1], "verdict": v, "metrics_id": e["ids"]["auc_prob"]})
    return rows


# ---------------------------------------------------------------- regression (S)
S_PUBLISHED = {"mae": 14.33, "rmse": 69.8, "r2": 0.98}
S_CHAIN = [("A1", None, "theo bài"), ("A2", "A1", "max_features = 1/3"), ("T1", "A1", "bỏ phần giờ closed_at, sys_updated_at"),
           ("T2", "A1", "bỏ mọi cột chỉ có sau khi xong"), ("T3", "A1", "đích resolved_at - opened_at"),
           ("T4", "A1", "chia theo thời gian"), ("T5", "A1", "điền thiếu, mã hoá chỉ học trên train"),
           ("U1", "A1", "T2+T5"), ("U2", "U1", "U1+T4"), ("U3", None, "U2+T3, 14 đầu vào, quần thể khối R")]


def boot_reg(pred, seed):
    codes, uniq = pd.factorize(pred.cluster)
    W = C.boot_weights(len(uniq), seed).astype(float)
    y, p, med = pred.y.to_numpy(), pred.p_RF.to_numpy(), pred.p_median.to_numpy()
    S = C.cluster_sums(codes, [np.abs(p - y), (p - y) ** 2, np.abs(med - y), np.ones(len(y)), y, y * y], len(uniq))
    ae, se, aem, n, sy, syy = (W @ S).T
    return {"mae": ae / n, "rmse": np.sqrt(se / n), "r2": 1 - se / (syy - sy ** 2 / n), "ratio": ae / aem}


def ablation_S(S):
    rows, cache = [], {}
    for code, base, label in S_CHAIN:
        rid = f"{code}-s42"
        if rid not in S:
            continue
        run = S[rid]
        pred = preds("S", rid)
        boot = boot_reg(pred, C.BOOT_SEED)
        cache[code] = (pred, boot, run)
        src, run_id = f"S_{rid}.json", f"S-{rid}"
        ids = {}
        ae, n = float(np.abs(pred.p_RF - pred.y).sum()), len(pred)
        ids["mae"] = M.add(f"S.{code}.mae", run["test"]["mae"], src, run_id, "sum|p-y|/n (hours)", ae, n,
                           C.ci(boot["mae"]))
        ids["rmse"] = M.add(f"S.{code}.rmse", run["test"]["rmse"], src, run_id, "sqrt(mean((p-y)^2)) (hours)",
                            ci95=C.ci(boot["rmse"]))
        ids["r2"] = M.add(f"S.{code}.r2", run["test"]["r2"], src, run_id, "1 - SSE/SST", ci95=C.ci(boot["r2"]))
        ids["median_ae"] = M.add(f"S.{code}.median_ae", run["test"]["median_ae"], src, run_id, "median|p-y| (hours)")
        ids["base_mae"] = M.add(f"S.{code}.median_baseline_mae", run["baseline_train_median"]["mae"], src, run_id,
                                "MAE of predicting the training median")
        ids["ratio"] = M.add(f"S.{code}.mae_ratio", run["mae_ratio_to_median_baseline"], src, run_id,
                             "MAE / MAE of the training-median predictor", run["test"]["mae"],
                             run["baseline_train_median"]["mae"], C.ci(boot["ratio"]))
        row = {"run": code, "change": label, "compared_with": base or "", "train_n": run["counts"]["train"],
               "test_n": run["counts"]["test"], "features": run["counts"]["features"], "mae_h": run["test"]["mae"],
               "rmse_h": run["test"]["rmse"], "r2": run["test"]["r2"], "median_ae_h": run["test"]["median_ae"],
               "median_baseline_mae_h": run["baseline_train_median"]["mae"],
               "mae_ratio": run["mae_ratio_to_median_baseline"], "ratio_lo": C.ci(boot["ratio"])[0],
               "ratio_hi": C.ci(boot["ratio"])[1], "train_mae_h": run["train"]["mae"], "train_r2": run["train"]["r2"],
               "test_target_sd_h": run["target"]["test"]["sd_ddof0"], "test_target_skew": run["target"]["test"]["skew"],
               "delta_ratio": None, "delta_lo": None, "delta_hi": None, "paired": "", "metrics_id": ids["ratio"]}
        if "baseline_arithmetic" in run:
            a = run["baseline_arithmetic"]
            M.add(f"S.{code}.arithmetic_mae", a["mae"], src, run_id, "MAE of subtracting the time parts")
            M.add(f"S.{code}.arithmetic_rmse", a["rmse"], src, run_id, "RMSE of subtracting the time parts")
            row.update(arithmetic_mae_h=a["mae"], arithmetic_rmse_h=a["rmse"])
        if base:
            bp, bb, br = cache[base]
            paired = np.array_equal(pred.row.to_numpy(), bp.row.to_numpy())
            other = bb if paired else boot_reg(bp, C.BOOT_SEED + 1)
            d = run["mae_ratio_to_median_baseline"] - br["mae_ratio_to_median_baseline"]
            lohi = C.ci(boot["ratio"] - other["ratio"])
            M.add(f"S.{code}.delta_mae_ratio", d, src, run_id, f"mae_ratio(S-{rid}) - mae_ratio(S-{base}-s42)",
                  ci95=lohi, note="paired bootstrap" if paired else "unpaired bootstrap (different test rows)")
            row.update(delta_ratio=d, delta_lo=lohi[0], delta_hi=lohi[1], paired="yes" if paired else "no",
                       metrics_id=f"S.{code}.delta_mae_ratio")
        rows.append(row)
    return pd.DataFrame(rows), cache


def published_S(S, cache):
    rows = []
    seeds = [S[r]["test"] for r in S if r.startswith("A1-s")]
    for variant in ("A1", "A2"):
        pred, boot, run = cache[variant]
        t = run["test"]
        rel = {k: abs(t[k] - S_PUBLISHED[k]) / S_PUBLISHED[k] for k in ("mae", "rmse")}
        dr2 = abs(t["r2"] - S_PUBLISHED["r2"])
        if dr2 <= 0.01 and max(rel.values()) <= 0.15:
            v = YES
        elif dr2 <= 0.03 and max(rel.values()) <= 0.50:
            v = NEAR
        else:
            v = NO
        M.add(f"S.{variant}.verdict", v, f"S_{variant}-s42.json", f"S-{variant}-s42", "rules of protocol P6")
        for k, pub in S_PUBLISHED.items():
            lo, hi = min(s[k] for s in seeds), max(s[k] for s in seeds)
            note = ""
            if variant == "A1":
                M.add(f"S.A1.{k}.seed_min", lo, "S_A1-s42.json", "S-A1", "minimum over 5 split seeds")
                M.add(f"S.A1.{k}.seed_max", hi, "S_A1-s42.json", "S-A1", "maximum over 5 split seeds")
                note = "published value inside the 5-seed range" if lo <= pub <= hi else \
                    "published value outside the 5-seed range"
            rows.append({"study": "Caturkusuma et al. 2025", "source": "Table 4, p. 15", "variant": variant,
                         "primary": variant == "A1", "model": "RandomForestRegressor", "metric": k, "published": pub,
                         "ours": t[k], "ci_lo": C.ci(boot[k])[0], "ci_hi": C.ci(boot[k])[1], "difference": t[k] - pub,
                         "seed_min": lo if variant == "A1" else None, "seed_max": hi if variant == "A1" else None,
                         "verdict": v, "note": note, "metrics_id": f"S.{variant}.{k}"})
    return rows


# ---------------------------------------------------------------- block M
M_PUBLISHED = {"RF": dict(accuracy=.8273, auc_prob=.9138, f1=.8980, precision=.8634, recall=.9355, mcc=.637),
               "LR": dict(accuracy=.6155), "GB": dict(accuracy=.8134)}
M_CHAIN = [("A1", None, "theo mã công bố (34 cột)"), ("A2", "A1", "RF theo siêu tham số tr. 8"),
           ("A3", "A1", "thêm cột loại 1"), ("A4", "A1", "thêm cột loại 1 và 2"),
           ("A5", "A1", "loại 1+2, bỏ tr_status và quality_score"), ("B1", "A1", "chia theo build"),
           ("B2", "A1", "chia theo thời gian"), ("B3", "B2", "B2, một dòng mỗi build, học tiền xử lý trên train")]
M_LEAK_PUBLISHED = {"A3": .9467, "A4": .9714}


def block_M(Mr):
    pub_rows, abl, cache = [], [], {}
    for code, base, label in M_CHAIN:
        rid = f"{code}-s42"
        if rid not in Mr:
            continue
        run = Mr[rid]
        entries = {}
        for model in run["models"]:
            m = run["models"][model]["test"]
            pred = preds("M", rid)
            boot, mino = boot_clf(pred, f"p_{model}", None, C.BOOT_SEED)
            vals = {"accuracy": m["accuracy"], "auc_prob": m["auc_prob"], "f1": m["class1"]["f1"],
                    "precision": m["class1"]["precision"], "recall": m["class1"]["recall"], "mcc": m["mcc"]}
            bkey = {"f1": "f1_1", "precision": "precision1", "recall": "recall1"}
            cis = {k: C.ci(boot[bkey.get(k, k)]) for k in vals}
            for k, v in vals.items():
                M.add(f"M.{code}.{model}.{k}", v, f"M_{rid}.json", f"M-{rid}",
                      CLF_FORMULA.get(k, k) + " (class 1 = build passed)", ci95=cis[k])
            entries[model] = dict(vals=vals, ci=cis, boot=boot, pred=pred, m=m)
        cache[code] = entries
        seeds = [Mr[r]["models"]["RF"]["test"]["auc_prob"] for r in Mr if r.startswith(f"{code}-s")]
        e = entries["RF"]
        row = {"run": code, "change": label, "compared_with": base or "", "test_n": e["m"]["n"],
               "test_share_passed": e["m"]["prevalence_class1"], **e["vals"], "auc_prob_lo": e["ci"]["auc_prob"][0],
               "auc_prob_hi": e["ci"]["auc_prob"][1], "seeds": len(seeds), "auc_prob_seed_min": min(seeds),
               "auc_prob_seed_max": max(seeds), "majority_baseline_accuracy": e["m"]["majority_baseline_accuracy"],
               "balanced_accuracy": e["m"]["balanced_accuracy"], "pr_auc_minority": e["m"]["pr_auc_minority"],
               "delta_auc_prob": None, "delta_lo": None, "delta_hi": None, "paired": "", "delta_accuracy": None,
               "metrics_id": f"M.{code}.RF.auc_prob"}
        if base:
            b = cache[base]["RF"]
            d = e["vals"]["auc_prob"] - b["vals"]["auc_prob"]
            lohi, paired = diff_ci(e["pred"], "p_RF", e["boot"]["auc_prob"], b["pred"], "p_RF")
            M.add(f"M.{code}.RF.delta_auc_prob", d, f"M_{rid}.json", f"M-{rid}",
                  f"auc_prob(M-{rid}) - auc_prob(M-{base}-s42)", ci95=lohi,
                  note="paired bootstrap" if paired else "unpaired bootstrap")
            da = e["vals"]["accuracy"] - b["vals"]["accuracy"]
            M.add(f"M.{code}.RF.delta_accuracy", da, f"M_{rid}.json", f"M-{rid}",
                  f"accuracy(M-{rid}) - accuracy(M-{base}-s42)")
            row.update(delta_auc_prob=d, delta_lo=lohi[0], delta_hi=lohi[1], paired="yes" if paired else "no",
                       delta_accuracy=da, metrics_id=f"M.{code}.RF.delta_auc_prob")
        abl.append(row)
    if "A1" in cache:
        rf = cache["A1"]["RF"]["vals"]
        d = max(abs(rf["accuracy"] - M_PUBLISHED["RF"]["accuracy"]), abs(rf["auc_prob"] - M_PUBLISHED["RF"]["auc_prob"]))
        verdict = YES if d <= 0.010 else (NEAR if d <= 0.030 else NO)
        M.add("M.A1.verdict", verdict, "M_A1-s42.json", "M-A1-s42", "rules of protocol P6 (RF accuracy and ROC AUC)")
        for model, pubs in M_PUBLISHED.items():
            for k, pub in pubs.items():
                e = cache["A1"][model]
                pub_rows.append({"study": "Mishra et al. 2026", "source": "Tables 7-8, pp. 12-14", "variant": "A1",
                                 "primary": True, "model": model, "metric": k, "published": pub, "ours": e["vals"][k],
                                 "ci_lo": e["ci"][k][0], "ci_hi": e["ci"][k][1], "difference": e["vals"][k] - pub,
                                 "verdict": verdict if model == "RF" and k in ("accuracy", "auc_prob")
                                 else "descriptive", "metrics_id": f"M.A1.{model}.{k}"})
        for code, pub in M_LEAK_PUBLISHED.items():
            if code in cache:
                e = cache[code]["RF"]
                pub_rows.append({"study": "Mishra et al. 2026", "source": "Tables 5-6, pp. 11-12", "variant": code,
                                 "primary": False, "model": "RF", "metric": "accuracy", "published": pub,
                                 "ours": e["vals"]["accuracy"], "ci_lo": e["ci"]["accuracy"][0],
                                 "ci_hi": e["ci"]["accuracy"][1], "difference": e["vals"]["accuracy"] - pub,
                                 "verdict": "descriptive", "metrics_id": f"M.{code}.RF.accuracy"})
    return pub_rows, pd.DataFrame(abl)


# ---------------------------------------------------------------- block R
METHODS = ["R0", "R1", "R2", "R3", "R4"]


def day_lists(may, keys):
    """keys: method -> score (higher first). Ties: opened first, then number (the file is already in that order)."""
    y = may.y.to_numpy()
    days = sorted(may.day.unique())
    rng = np.random.default_rng(C.BOOT_SEED)
    n_boot = C.N_BOOT
    point = {m: {"hits": [], "picks": [], "late": [], "selected": np.zeros(len(may), bool)} for m in keys}
    boot = {m: {"hits": np.zeros(n_boot), "picks": np.zeros(n_boot), "recall_sum": np.zeros(n_boot)}
            for m in list(keys) + ["R0"]}
    late_total = np.zeros(n_boot)
    r0 = {"hits": [], "picks": [], "late": []}
    for d in days:
        ix = np.flatnonzero((may.day == d).to_numpy())
        n = len(ix)
        W = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
        late_b = W @ y[ix]
        late_total += late_b
        for m, score in keys.items():
            order = np.argsort(-score[ix], kind="stable")
            top = ix[order[:50]]
            point[m]["selected"][top] = True
            point[m]["hits"].append(int(y[top].sum()))
            point[m]["picks"].append(len(top))
            point[m]["late"].append(int(y[ix].sum()))
            Ws = W[:, order]
            cum = np.cumsum(Ws, axis=1)
            take = np.minimum(cum, 50) - np.minimum(cum - Ws, 50)
            h = take @ y[ix][order]
            boot[m]["hits"] += h
            boot[m]["picks"] += take.sum(axis=1)
            boot[m]["recall_sum"] += np.where(late_b > 0, h / np.maximum(late_b, 1), 0)
        k = min(50, n)
        r0["hits"].append(k * y[ix].mean())
        r0["picks"].append(k)
        r0["late"].append(int(y[ix].sum()))
        boot["R0"]["hits"] += k * late_b / n
        boot["R0"]["picks"] += k
        boot["R0"]["recall_sum"] += k / n
    point["R0"] = r0
    drng = np.random.default_rng(C.BOOT_SEED + 2)
    draw = drng.integers(0, len(days), (n_boot, len(days)))
    out = {}
    for m, p in point.items():
        hits, picks, late = (np.asarray(p[k], float) for k in ("hits", "picks", "late"))
        out[m] = {"hits": float(hits.sum()), "picks": int(picks.sum()), "late": int(late.sum()), "days": len(days),
                  "precision": float(hits.sum() / picks.sum()), "recall_day_mean": float(np.mean(hits / late)),
                  "recall_pooled": float(hits.sum() / late.sum()), "selected": p.get("selected"),
                  "boot_precision": boot[m]["hits"] / boot[m]["picks"],
                  "boot_recall_pooled": boot[m]["hits"] / late_total,
                  "boot_precision_days": hits[draw].sum(axis=1) / picks[draw].sum(axis=1)}
    cap = sum(min(50, int(may.y[may.day == d].sum())) for d in days)
    return out, cap, days


R1_SCOPE = ("R1 is the current rule's order (priority, then opening time) applied to newly arrived tickets at "
            "opened + 4 h; it is not a measurement of the current process.")


def block_R():
    res = C.read_json(C.OUT / "R_results.json")
    sel = C.read_json(C.OUT / "R_selection.json")
    pred = pd.read_csv(C.OUT / "R_test_pred.csv.gz")
    prim = res["primary"]
    may = pred[pred.in_may_list == 1].reset_index(drop=True)
    keys = {"R1": -may.priority.str[0].astype(int).to_numpy().astype(float), "R2": may.p_R2.to_numpy(),
            "R3": may[f"pc_{prim['R3']}"].to_numpy(), "R4": may[f"pc_{prim['R4']}"].to_numpy()}
    lists, cap, days = day_lists(may, keys)
    src = "R_results.json"
    names = {"R0": "chọn ngẫu nhiên", "R1": "thứ tự luật hiện tại trên phiếu mới, mốc 4 giờ", "R2": "luật SQL",
             "R3": "hồi quy logistic", "R4": "LightGBM"}
    y_all = pred.y.to_numpy()
    codes, uniq = pd.factorize(pred.cluster)
    W = C.boot_weights(len(uniq))
    rows, all_ap, cal = [], {}, {}
    for m in METHODS:
        e = lists[m]
        run_id = f"R-{prim.get(m, m)}"
        lo_hi = C.ci(e["boot_precision"])
        ids = {"p50": M.add(f"R.{m}.precision_at_50", e["precision"], "R_test_pred.csv.gz", run_id,
                            "hits / picks over the May day lists" if m != "R0" else
                            "sum(min(50,n_d)*late_d/n_d) / sum(min(50,n_d))", e["hits"], e["picks"], lo_hi,
                            R1_SCOPE if m == "R1" else None),
               "p50_days": M.add(f"R.{m}.precision_at_50.ci_day_bootstrap", C.ci(e["boot_precision_days"]),
                                 "R_test_pred.csv.gz", run_id, "95% interval when whole days are resampled"),
               "r_day": M.add(f"R.{m}.recall_at_50_day_mean", e["recall_day_mean"], "R_test_pred.csv.gz", run_id,
                              "mean over days of hits_d/late_d"),
               "r_pool": M.add(f"R.{m}.recall_at_50_pooled", e["recall_pooled"], "R_test_pred.csv.gz", run_id,
                               "total hits / total late", e["hits"], e["late"], C.ci(e["boot_recall_pooled"]))}
        row = {"method": m, "name": names[m], "config": prim.get(m, ""), "precision_at_50": e["precision"],
               "ci_lo": lo_hi[0], "ci_hi": lo_hi[1], "ci_day_lo": C.ci(e["boot_precision_days"])[0],
               "ci_day_hi": C.ci(e["boot_precision_days"])[1], "hits": e["hits"], "picks": e["picks"],
               "recall_at_50_day_mean": e["recall_day_mean"], "recall_at_50_pooled": e["recall_pooled"],
               "metrics_id": ids["p50"]}
        if m in ("R2", "R3", "R4"):
            cfg = prim[m]
            c = res["configs"][cfg]
            col = "p_R2" if m == "R2" else f"pc_{cfg}"
            auc, ap = C.boot_auc_ap(W, codes, y_all, pred[col].to_numpy())
            all_ap[m] = ap
            t = c["test"]
            row.update(auc_prob=t["auc_prob"], auc_lo=C.ci(auc)[0], auc_hi=C.ci(auc)[1], pr_auc_late=t["pr_auc_late"],
                       ece=c.get("calibration_after_platt", c["calibration_before"])["ece"],
                       accuracy=t["accuracy"], balanced_accuracy=t["balanced_accuracy"], mcc=t["mcc"])
            M.add(f"R.{m}.auc_prob", t["auc_prob"], src, run_id, "ROC AUC on the 3,232 TEST tickets", ci95=C.ci(auc))
            M.add(f"R.{m}.pr_auc_late", t["pr_auc_late"], src, run_id, "average precision of the late class",
                  ci95=C.ci(ap))
        rows.append(row)
    M.add("R.precision_at_50.perfect", cap / lists["R2"]["picks"], "R_test_pred.csv.gz", "R",
          "sum(min(50,late_d)) / picks", cap, lists["R2"]["picks"])
    M.add("R.list.days", len(days), "R_test_pred.csv.gz", "R", "working days in May with a list")
    M.add("R.list.tickets", len(may), "R_test_pred.csv.gz", "R", "TEST tickets on a May list")
    M.add("R.list.late", int(may.y.sum()), "R_test_pred.csv.gz", "R", "late tickets on May lists")

    deltas = {}
    for a, b in (("R4", "R2"), ("R4", "R3"), ("R4", "R1"), ("R4", "R0"), ("R3", "R2")):
        d = lists[a]["precision"] - lists[b]["precision"]
        lohi = C.ci(lists[a]["boot_precision"] - lists[b]["boot_precision"])
        deltas[f"{a}-{b}"] = (d, lohi)
        M.add(f"R.delta_precision_at_50.{a}_minus_{b}", d, "R_test_pred.csv.gz", "R",
              f"P@50({a}) - P@50({b}), paired incident bootstrap within day lists", ci95=lohi,
              note="primary comparison" if (a, b) == ("R4", "R2") else
              ("descriptive; " + R1_SCOPE if b == "R1" else "descriptive"))

    # without the list of 2 May (descriptive, added at review)
    rest = may[may.day != "2016-05-02"].reset_index(drop=True)
    keys2 = {k: v[(may.day != "2016-05-02").to_numpy()] for k, v in keys.items()}
    l2, _, d2 = day_lists(rest, keys2)
    for m in METHODS:
        M.add(f"R.{m}.precision_at_50.without_2_may", l2[m]["precision"], "R_test_pred.csv.gz", "R",
              "as P@50, 2 May list removed (descriptive)", l2[m]["hits"], l2[m]["picks"])
        next(r for r in rows if r["method"] == m)["precision_at_50_without_2_may"] = l2[m]["precision"]

    # protocol F.3: Precision@50 and recall@50 for every classification run of block R, selected or not
    # (descriptive; computed from the saved TEST probabilities, nothing is refitted)
    cfgs = [f"{m}_{imb}" for m in ("R3", "R4") for imb in ("none", "weight", "ros")]
    by_cfg, _, _ = day_lists(may, {c: may[f"pc_{c}"].to_numpy() for c in cfgs})
    for c in cfgs:
        e = by_cfg[c]
        note = "selected on VAL" if c in prim.values() else "not selected on VAL, descriptive"
        M.add(f"R.{c}.precision_at_50", e["precision"], "R_test_pred.csv.gz", f"R-{c}",
              "hits / picks over the May day lists", e["hits"], e["picks"], C.ci(e["boot_precision"]), note)
        M.add(f"R.{c}.recall_at_50_day_mean", e["recall_day_mean"], "R_test_pred.csv.gz", f"R-{c}",
              "mean over days of hits_d/late_d", note=note)
        M.add(f"R.{c}.recall_at_50_pooled", e["recall_pooled"], "R_test_pred.csv.gz", f"R-{c}",
              "total hits / total late", e["hits"], e["late"], C.ci(e["boot_recall_pooled"]), note)

    # deployment gate, offline part (point estimates)
    r4, r3, r2 = prim["R4"], prim["R3"], "R2"
    ece = res["configs"][r4]["calibration_after_platt"]["ece"]
    M.add("R.R4.ece", ece, src, f"R-{r4}", "10 equal-count bins, after Platt, 3,232 TEST tickets")
    selected = lists["R4"]["selected"]
    overall = lists["R4"]["recall_pooled"]
    locs = []
    for loc in P.LOCATIONS:
        at = (may.location == loc).to_numpy()
        late = int(may.y[at].sum())
        hit = int(may.y[at & selected].sum())
        recall = hit / late if late else None
        mid = M.add(f"R.R4.recall_at_50.{loc.replace(' ', '_')}", recall, "R_test_pred.csv.gz", f"R-{r4}",
                    "late tickets of the location on the list / late tickets of the location", hit, late)
        locs.append({"location": loc, "test_tickets": int((pred.location == loc).sum()),
                     "may_list_tickets": int(at.sum()), "late": late, "selected_late": hit, "recall_at_50": recall,
                     "threshold_half_overall": overall / 2, "pass": recall >= overall / 2, "metrics_id": mid})
    p4, p3, p2 = (lists[m]["precision"] for m in ("R4", "R3", "R2"))
    worst = min(x["recall_at_50"] for x in locs)
    gate = [("1", "Precision@50 >= 65%", p4, 0.65, p4 >= 0.65),
            ("2", "Precision@50 >= SQL rule + 5 points", p4, p2 + 0.05, p4 >= p2 + 0.05),
            ("3", "Precision@50 >= logistic regression + 2 points", p4, p3 + 0.02, p4 >= p3 + 0.02),
            ("4", "ECE <= 0.08 after Platt", ece, 0.08, ece <= 0.08),
            ("5", "NF-05: recall@50 of every location >= half of overall (worst location shown)", worst, overall / 2,
             all(x["pass"] for x in locs))]
    gate_rows = [{"item": i, "condition": c, "value": v, "required": req, "result": "đạt" if ok else "trượt",
                  "part_of_gate": True} for i, c, v, req, ok in gate]
    passed = all(g[4] for g in gate)
    for i, _, v, req, ok in gate:
        M.add(f"R.gate.{i}", "pass" if ok else "fail", "R_test_pred.csv.gz", "R-gate", "point estimate vs threshold",
              v, req)
    M.add("R.gate.offline", "pass" if passed else "fail", "R_test_pred.csv.gz", "R-gate", "all five items pass")
    ml_beats = deltas["R4-R2"][1][0] > 0
    M.add("R.verdict.ml_beats_sql", ml_beats, "R_test_pred.csv.gz", "R",
          "lower 95% bound of P@50(R4) - P@50(R2) > 0")
    gate_rows += [
        {"item": "p95", "condition": "latency within budget", "value": None, "required": None, "result": "không đo",
         "part_of_gate": False},
        {"item": "target", "condition": "Precision@50 >= 75% (target, report only)", "value": p4, "required": 0.75,
         "result": "đạt" if p4 >= 0.75 else "trượt", "part_of_gate": False},
        {"item": "target", "condition": "ECE <= 0.05 (target, report only)", "value": ece, "required": 0.05,
         "result": "đạt" if ece <= 0.05 else "trượt", "part_of_gate": False},
        {"item": "report", "condition": "PR-AUC of the late class, LightGBM vs SQL rule",
         "value": res["configs"][r4]["test"]["pr_auc_late"], "required": res["configs"][r2]["test"]["pr_auc_late"],
         "result": "chỉ báo cáo", "part_of_gate": False}]
    below = int((may[f"pc_{r4}"].to_numpy()[selected] < 0.11).sum())
    M.add("R.R4.picks_below_p_star", below, "R_test_pred.csv.gz", f"R-{r4}", "picked tickets with p < 0.11", below,
          lists["R4"]["picks"])
    if p4 > 0.95:
        C.log("STOP: Precision@50 above 95% - audit for leakage")

    # groups (primary LightGBM and SQL rule)
    groups = [("priority", "3", pred.priority.str[0] == "3"), ("priority", "4", pred.priority.str[0] == "4"),
              ("group size in FIT", "<=50", pred.group_fit_tickets <= 50),
              ("group size in FIT", "51-300", (pred.group_fit_tickets > 50) & (pred.group_fit_tickets <= 300)),
              ("group size in FIT", ">300", pred.group_fit_tickets > 300)]
    gr = []
    for dim, val, mask in groups:
        mask = mask.to_numpy()
        for m, cfg, col, thr in (("R4", r4, f"pc_{r4}", res["configs"][r4]["threshold"]),
                                 ("R2", "R2", "p_R2", res["configs"]["R2"]["threshold"])):
            sub = pred[mask]
            key = f"R.group.{dim.split()[0]}.{val}.{m}"
            row = {"dimension": dim, "group": val, "method": m, "tickets": int(mask.sum()), "late": int(sub.y.sum())}
            M.add(f"{key}.tickets", int(mask.sum()), "R_test_pred.csv.gz", f"R-{cfg}", "TEST tickets in the group")
            if mask.sum() < 50:
                row["note"] = "quá ít"
            else:
                mm = C.clf_metrics(sub.y.to_numpy(), sub[col].to_numpy(), thr=thr)
                size = may.group_fit_tickets
                gm = {"3": may.priority.str[0] == "3", "4": may.priority.str[0] == "4", "<=50": size <= 50,
                      "51-300": (size > 50) & (size <= 300), ">300": size > 300}[val].to_numpy()
                s = lists[m]["selected"]
                hit, late, pk = int(may.y[gm & s].sum()), int(may.y[gm].sum()), int((gm & s).sum())
                row.update(late_share=mm["prevalence_class1"], auc_prob=mm["auc_prob"], pr_auc_late=mm["pr_auc_class1"],
                           accuracy=mm["accuracy"], balanced_accuracy=mm["balanced_accuracy"],
                           ece=C.ece10(sub.y.to_numpy().astype(float), sub[col].to_numpy()), picks=pk,
                           precision_of_picks=hit / pk if pk else None, recall_at_50=hit / late if late else None)
                for k in ("auc_prob", "pr_auc_late", "ece", "precision_of_picks", "recall_at_50"):
                    M.add(f"{key}.{k}", row[k], "R_test_pred.csv.gz", f"R-{cfg}", f"{k} within the group")
            gr.append(row)
    return {"res": res, "sel": sel, "pred": pred, "table": pd.DataFrame(rows), "gate": pd.DataFrame(gate_rows),
            "locations": pd.DataFrame(locs), "groups": pd.DataFrame(gr), "lists": lists, "passed": passed,
            "ml_beats": ml_beats, "by_cfg": by_cfg}


# ---------------------------------------------------------------- imbalance table
def imbalance(F, R, cacheF):
    rows = []
    labels = {"smote": "SMOTE", "none": "không xử lý", "weight": "trọng số lớp", "ros": "RandomOverSampler"}
    for setting, code, imb in (("C0", "C0", "smote"), ("B7", "B7", "none"), ("B8", "B8", "weight"),
                               ("G2", "G2", "smote"), ("G2", "G2none", "none"), ("G2", "G2weight", "weight")):
        rid = f"{code}-s42"
        if rid not in F:
            continue
        run = F[rid]
        for model in ("XGB", "LR"):
            res = run["models"][model]
            key = "test_at_val_threshold" if "test_at_val_threshold" in res else "test"
            e = cacheF.get((code, model)) or clf_entry("F", rid, run, model, key)
            seeds = [F[r]["models"][model]["test"]["auc_prob"] for r in F if r.startswith(f"{code}-s")]
            row = {"setting": setting, "handling": labels[imb], "model": model,
                   "train_share_class1_before": run["counts"]["train"]["share_class1"],
                   "train_share_class1_after": run["counts"]["train_after_resampling"]["share_class1"],
                   "test_share_class1": run["counts"]["test"]["share_class1"], "auc_prob": e["values"]["auc_prob"],
                   "auc_seed_min": min(seeds), "auc_seed_max": max(seeds),
                   "pr_auc_minority": e["values"]["pr_auc_minority"], "precision": e["values"]["precision"],
                   "recall": e["values"]["recall"], "f1": e["values"]["f1"], "mcc": e["values"]["mcc"],
                   "f1_at_0_5": res["test"]["minority"]["f1"], "mcc_at_0_5": res["test"]["mcc"],
                   "balanced_accuracy": e["values"]["balanced_accuracy"], "accuracy": e["values"]["accuracy"],
                   "threshold": e["m"]["threshold"], "metrics_id": e["ids"]["auc_prob"]}
            for stage, k in (("before", "calibration_before"), ("after", "calibration_after_platt")):
                if k in res:
                    for n, v in res[k].items():
                        row[f"{n}_{stage}"] = v
                        M.add(f"F.{code}.{model}.{n}_{stage}_platt", v, f"F_{rid}.json", f"F-{rid}",
                              f"calibration {n}, {stage} Platt")
            rows.append(row)
    if R:
        res, sel = R["res"], R["sel"]
        for m in ("R3", "R4"):
            for imb in ("none", "weight", "ros"):
                cfg = f"{m}_{imb}"
                c = res["configs"][cfg]
                t = c["test"]
                v = sel["validation"][cfg]
                row = {"setting": "R", "handling": labels[imb], "model": "LR" if m == "R3" else "LightGBM",
                       "train_share_class1_before": sel["counts"]["FIT"]["late_share"],
                       "train_share_class1_after": v["train_late_after_resampling"] / v["train_rows_after_resampling"],
                       "test_share_class1": sel["counts"]["TEST"]["late_share"], "auc_prob": t["auc_prob"],
                       "pr_auc_minority": t["pr_auc_minority"], "pr_auc_late": t["pr_auc_late"],
                       "precision": t["minority"]["precision"], "recall": t["minority"]["recall"],
                       "f1": t["minority"]["f1"], "precision_late": t["class1"]["precision"],
                       "recall_late": t["class1"]["recall"], "f1_late": t["class1"]["f1"], "mcc": t["mcc"],
                       "balanced_accuracy": t["balanced_accuracy"], "accuracy": t["accuracy"],
                       "threshold": t["threshold"], "val_pr_auc_late": v["val_pr_auc_late"],
                       "chosen_on_validation": sel["chosen_imbalance"][m] == imb, "metrics_id": f"R.{cfg}.auc_prob",
                       "precision_at_50": R["by_cfg"][cfg]["precision"],
                       "recall_at_50_pooled": R["by_cfg"][cfg]["recall_pooled"],
                       "recall_at_50_day_mean": R["by_cfg"][cfg]["recall_day_mean"]}
                for k in ("auc_prob", "pr_auc_minority", "pr_auc_late", "accuracy", "balanced_accuracy", "mcc"):
                    M.add(f"R.{cfg}.{k}", row[k], "R_results.json", f"R-{cfg}", f"{k} on TEST")
                for cl in ("class0", "class1"):
                    for k, val in t[cl].items():
                        M.add(f"R.{cfg}.{cl}.{k}", val, "R_results.json", f"R-{cfg}", f"{k} of {cl} at threshold")
                for stage, k in (("before", "calibration_before"), ("after", "calibration_after_platt")):
                    for n, val in c[k].items():
                        row[f"{n}_{stage}"] = val
                        M.add(f"R.{cfg}.{n}_{stage}_platt", val, "R_results.json", f"R-{cfg}",
                              f"calibration {n}, {stage} Platt")
                rows.append(row)
        # protocol D and F.2: the "everything is late" classification baseline
        b = res["baseline_all_late"]
        flat = {"accuracy": b["accuracy"], "balanced_accuracy": b["balanced_accuracy"], "mcc": b["mcc"],
                "auc_prob": b["auc_prob"], "pr_auc_minority": b["pr_auc_minority"], "pr_auc_late": b["pr_auc_class1"],
                "precision": b["minority"]["precision"], "recall": b["minority"]["recall"], "f1": b["minority"]["f1"],
                "precision_late": b["class1"]["precision"], "recall_late": b["class1"]["recall"],
                "f1_late": b["class1"]["f1"]}
        for k, v in flat.items():
            M.add(f"R.baseline_all_late.{k}", v, "R_results.json", "R-baseline",
                  f"{k} on the {b['n']} TEST tickets when every ticket is predicted late")
        rows.append({"setting": "R", "handling": "mốc: đoán tất cả là trễ", "model": "--",
                     "test_share_class1": sel["counts"]["TEST"]["late_share"], "threshold": b["threshold"],
                     "metrics_id": "R.baseline_all_late.accuracy", **flat})
    return pd.DataFrame(rows)


def details(F, S, Mr, R):
    """Register the remaining numbers that the evidence text quotes."""
    for prefix, group in (("F", F), ("S", S), ("M", Mr)):
        for rid, run in group.items():
            src = f"{prefix}_{rid}.json"
            for c in run.get("checks", []):
                if c["check_id"] in ("L9", "L10a", "L10b") and c["value"] is not None:
                    M.add(f"checks.{c['run_id']}.{c['check_id']}", c["value"], src, run["run_id"], c["detail"][:160])
    for rid, run in F.items():
        for part, v in run["counts"].items():
            if v:
                M.add(f"F.{rid}.counts.{part}.n", v["n"], f"F_{rid}.json", run["run_id"], "rows")
                M.add(f"F.{rid}.counts.{part}.class1", v["class1"], f"F_{rid}.json", run["run_id"], "rows of class 1")
                M.add(f"F.{rid}.counts.{part}.share_class1", v["share_class1"], f"F_{rid}.json", run["run_id"],
                      "class1/n", v["class1"], v["n"])
    for variant in ("A2",):
        runs = [F[r] for r in F if r.startswith(f"{variant}-s")]
        if runs:
            for model in runs[0]["models"]:
                for k in ("precision", "recall", "f1"):
                    vals = [r["models"][model]["test"]["class1"][k] for r in runs]
                    M.add(f"F.{variant}.{model}.{k}.seed_min", min(vals), f"F_{variant}-s42.json", f"F-{variant}",
                          "minimum over the split seeds")
                    M.add(f"F.{variant}.{model}.{k}.seed_max", max(vals), f"F_{variant}-s42.json", f"F-{variant}",
                          "maximum over the split seeds")
    if "C0-s42" in F and "determinism" in F["C0-s42"]:
        M.add("F.determinism.max_abs_difference", F["C0-s42"]["determinism"]["max_abs_difference_XGB"],
              "F_C0-s42.json", "F-C0-s42", "XGBoost test probabilities, F-C0 refit vs F-A2 seed 42")
    if "A1-s42" in S:
        a1 = S["A1-s42"]
        for i, (name, v) in enumerate(a1["feature_importance_top10"], 1):
            M.add(f"S.A1.importance.{i:02d}.{name}", v, "S_A1-s42.json", "S-A1-s42", "impurity importance, rank order")
        for q in a1["mae_by_target_quintile"]:
            M.add(f"S.A1.quintile{q['quintile']}.mae", q["mae"], "S_A1-s42.json", "S-A1-s42", "MAE within the quintile")
    if "B1-s42" in F:
        counts = F["B1-s42"]["counts"]
        kept = counts["train"]["incidents"] + counts["test"]["incidents"]
        total = next(r["observed"] for r in C.read_json(C.OUT / "preflight.json")["conditions"]
                     if r["condition"] == "UCI 498 incidents") if not C.SMOKE else kept
        M.add("F.excluded_incidents_without_resolved_at", total - kept, "F_B1-s42.json", "F-B1-s42",
              "incidents in the log (preflight.json) - incidents in F-B1 train and test", total, kept)
    if "A3-s42" in S:
        a3 = S["A3-s42"]
        for n, va, tr in zip(a3["train_sizes"], a3["validation_rmse_mean"], a3["train_rmse_mean"]):
            M.add(f"S.A3.validation_rmse.n{n}", va, "S_A3-s42.json", "S-A3-s42", "mean of 5 unshuffled folds (hours)")
            M.add(f"S.A3.train_rmse.n{n}", tr, "S_A3-s42.json", "S-A3-s42", "mean of 5 unshuffled folds (hours)")
    if R:
        sel = R["sel"]
        for k, v in sel["counts"].items():
            M.add(f"R.counts.{k}.n", v["n"], "R_selection.json", "R", "tickets")
            M.add(f"R.counts.{k}.late_share", v["late_share"], "R_selection.json", "R", "late/n", v["late"], v["n"])
        for cfg, v in sel["validation"].items():
            M.add(f"R.{cfg}.val_pr_auc_late", v["val_pr_auc_late"], "R_selection.json", f"R-{cfg}",
                  "average precision on VAL")
            M.add(f"R.{cfg}.threshold", v["threshold_mcc_on_val"], "R_selection.json", f"R-{cfg}",
                  "highest MCC on VAL, calibrated probabilities")
        M.add("R.determinism.max_abs_difference", sel["determinism_R4_val"]["max_abs_difference"], "R_selection.json",
              "R", "LightGBM refit, VAL probabilities")
        for c in sel["checks_before_test"]:
            if c["check_id"] in ("L9", "L10a") and c["value"] is not None:
                M.add(f"checks.{c['run_id']}.{c['check_id']}", c["value"], "R_selection.json", "R", c["detail"][:160])


def main():
    timer = C.Timer()
    OUT.mkdir(parents=True, exist_ok=True)
    F, S, Mr = load("F"), load("S"), load("M")
    R = block_R() if (C.OUT / "R_results.json").exists() else None
    pub_rows, tables, cacheF, cacheS = [], {}, {}, {}
    if F:
        pub_rows += published_F(F)
        tables["ablation_F"], cacheF = ablation_F(F)
    if S and "A1-s42" in S:
        tables["ablation_S"], cacheS = ablation_S(S)
        pub_rows += published_S(S, cacheS)
    if Mr:
        m_pub, tables["ablation_M"] = block_M(Mr)
        pub_rows += m_pub
    tables["published_vs_ours"] = pd.DataFrame(pub_rows)
    tables["imbalance"] = imbalance(F, R, cacheF)
    if "A3-s42" in S:
        a3 = S["A3-s42"]
        tables["learning_curve"] = pd.DataFrame(
            {"train_size": a3["train_sizes"], "validation_rmse_h": a3["validation_rmse_mean"],
             "train_rmse_h": a3["train_rmse_mean"],
             "metrics_id": [f"S.A3.validation_rmse.n{n}" for n in a3["train_sizes"]]})
    if R:
        tables["reference"] = R["table"]
        tables["gate"] = R["gate"]
        tables["groups"] = R["groups"]
        tables["locations"] = R["locations"]

    checks = []
    for group in (F, S, Mr):
        for run in group.values():
            checks += run.get("checks", [])
    if R:
        checks += R["res"]["checks"]
    checks = pd.DataFrame(checks)[["run_id", "check_id", "value", "threshold", "status", "detail"]]
    checks.to_csv(OUT / "checks.csv", index=False, lineterminator="\n")
    for (cid, status), n in checks.groupby(["check_id", "status"]).size().items():
        M.add(f"checks.{cid}.{status}", int(n), "03_derived/checks.csv", "all", "number of check rows with this status")
    details(F, S, Mr, R)

    excluded = M.d.get("F.excluded_incidents_without_resolved_at", {}).get("value")
    report.write_tables(OUT, tables, checks, excluded)
    report.write_figures(OUT, tables, R, cacheF, excluded)
    C.write_json(OUT / "metrics.json", {"generated": timer.stamp(), "script": "scripts/50_collect.py",
                                        "n_boot": C.N_BOOT, "boot_seed": C.BOOT_SEED, "metrics": M.d})
    if not C.SMOKE:
        shutil.copy(C.RAW / "env.json", OUT / "env.json")
    C.log(f"collected in {timer.stamp()['seconds']} s")


if __name__ == "__main__":
    main()
