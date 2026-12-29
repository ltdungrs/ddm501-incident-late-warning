"""Block R: the assignment's own setting (protocol section D).

Order: tuning inside FIT, choice on VAL, checks, raw/R_selection.json, then ONE scoring of TEST.
If TEST predictions already exist the script refuses to score again."""
import sqlite3
import sys
from pathlib import Path

import common as C
import numpy as np
import pandas as pd
import populations as P
from imblearn.over_sampling import RandomOverSampler
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

IMBALANCE = ["none", "weight", "ros"]
FOLDS = [("2016-03-17", "2016-03-20", "2016-03-27"), ("2016-03-24", "2016-03-27", "2016-04-03"),
         ("2016-03-31", "2016-04-03", "2016-04-14")]
GRID = {"R3": [{"C": c} for c in (0.1, 1, 10)],
        "R4": [{"num_leaves": a, "min_child_samples": b, "n_estimators": n}
               for a in (15, 31) for b in (20, 50) for n in (200, 400)]}
SQL = (Path(__file__).parent / "r2_rule.sql").read_text(encoding="utf-8")


def make(model, params, imb, cats):
    weight = "balanced" if imb == "weight" else None
    if model == "R3":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(categories=[cats[c] for c in P.CAT14], handle_unknown="ignore"), P.CAT14),
            ("num", StandardScaler(), P.NUM14)])
        return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000, class_weight=weight, **params))])
    return LGBMClassifier(learning_rate=0.05, deterministic=True, random_state=42, n_jobs=C.N_JOBS,
                          class_weight=weight, verbosity=-1, **params)


def fit(model, params, imb, enc, tab, rows, y):
    X = enc.frame(tab, rows)
    yy = y[rows]
    if imb == "ros":
        ix, yy = RandomOverSampler(random_state=42).fit_resample(np.arange(len(rows)).reshape(-1, 1), yy)
        X = X.iloc[ix[:, 0]].reset_index(drop=True)
    cats = {c: enc.keep[c] + ["UNKNOWN"] for c in P.CAT14}
    return make(model, params, imb, cats).fit(X, yy), yy


def prob(model, enc, tab, rows):
    return model.predict_proba(enc.frame(tab, rows))[:, 1]


def sql_rule(tab, fit_rows, y, rows):
    con = sqlite3.connect(":memory:")
    a = tab[["assignment_group", "subcategory"]]
    a.iloc[fit_rows].assign(late=y[fit_rows]).to_sql("fit", con, index=False)
    a.iloc[rows].assign(i=np.arange(len(rows))).to_sql("score", con, index=False)
    out = pd.read_sql(SQL, con)
    con.close()
    assert np.array_equal(out.i.to_numpy(), np.arange(len(rows)))
    return out.score.to_numpy()


def scores(y, p, thr, majority):
    m = C.clf_metrics(y, p, thr=thr, majority=majority)
    m["pr_auc_late"] = m["pr_auc_class1"]
    return m


def main():
    C.keep_awake()
    timer = C.Timer()
    if not C.SMOKE and (C.OUT / "R_test_pred.csv.gz").exists():
        sys.exit("TEST has already been scored (raw/R_test_pred.csv.gz exists); it is used once")
    tab = P.reference_table(C.load_log())
    y = C.smoke_labels(tab.y.to_numpy())
    idx = {k: P.window(tab, *v) for k, v in P.SPLITS_R.items()}
    fit_i, val_i, test_i = idx["FIT"], idx["VAL"], idx["TEST"]
    num = tab.number.to_numpy()
    seen = np.r_[fit_i, val_i]

    # ---- tuning inside FIT, no imbalance handling, mean PR-AUC of the late class over three folds
    tuning, best = {}, {}
    for model, grid in GRID.items():
        res = []
        for params in (grid[:2] if C.SMOKE else grid):
            vals = []
            for end, lo, hi in FOLDS:
                a, b = P.window(tab, "2016-03-01", end), P.window(tab, lo, hi)
                enc = P.UnknownEncoder(tab, a)
                m, _ = fit(model, params, "none", enc, tab, a, y)
                vals.append(float(average_precision_score(y[b], prob(m, enc, tab, b))))
            res.append({"params": params, "folds": vals, "mean_pr_auc_late": float(np.mean(vals))})
        tuning[model] = res
        best[model] = max(res, key=lambda r: r["mean_pr_auc_late"])["params"]
    C.log("tuning done")

    # ---- final models on FIT, choice on VAL, Platt on VAL, threshold on VAL
    enc = P.UnknownEncoder(tab, fit_i)
    models, val_info = {}, {}
    for model in GRID:
        for imb in IMBALANCE:
            m, yy = fit(model, best[model], imb, enc, tab, fit_i, y)
            pv = prob(m, enc, tab, val_i)
            platt = CalibratedClassifierCV(FrozenEstimator(m), method="sigmoid").fit(enc.frame(tab, val_i), y[val_i])
            pvc = platt.predict_proba(enc.frame(tab, val_i))[:, 1]
            thr = C.mcc_threshold(y[val_i], pvc)
            key = f"{model}_{imb}"
            models[key] = (m, platt, thr)
            val_info[key] = {"val_pr_auc_late": float(average_precision_score(y[val_i], pv)),
                             "val_auc": float(roc_auc_score(y[val_i], pv)), "threshold_mcc_on_val": thr,
                             "val_before_platt": C.calibration(y[val_i], pv),
                             "train_rows_after_resampling": len(yy), "train_late_after_resampling": int(yy.sum())}
    chosen = {model: max(IMBALANCE, key=lambda i: val_info[f"{model}_{i}"]["val_pr_auc_late"]) for model in GRID}

    # determinism: refit the chosen LightGBM with the same seed and compare on VAL (TEST is not touched)
    m2, _ = fit("R4", best["R4"], chosen["R4"], enc, tab, fit_i, y)
    det = float(np.abs(prob(m2, enc, tab, val_i) - prob(models[f"R4_{chosen['R4']}"][0], enc, tab, val_i)).max())

    # ---- checks that must run and be saved before TEST is scored
    run = "R"
    X_all = tab[P.F14]
    codes = enc.codes(tab, np.arange(len(tab)))
    known = np.minimum(tab.resolved.to_numpy(), (tab.opened + C.H72).to_numpy())
    t = tab.t.to_numpy()
    checks = [C.l1_same_incident(run, num, seen, test_i),
              C.l4_label_time(run, (tab.opened + C.H72).to_numpy()[seen], t[test_i]),
              C.l5_known_answer(run, int((known[test_i] <= t[test_i]).sum()), len(test_i))]
    extra = [c for c in enc.frame(tab, fit_i[:5]).columns if c not in P.F14]
    lacking = [c for c in P.F14 if c not in enc.frame(tab, fit_i[:5]).columns]
    checks.append(C.l6_posthoc(run, extra + lacking))
    other = np.setdiff1d(np.arange(len(tab)), fit_i)
    scr = tab.copy()
    s = C.scramble(tab.astype({c: str for c in P.NUM14}), other, P.CAT14, counts=[])
    for col in P.CAT14:
        scr[col] = s[col]
    enc2 = P.UnknownEncoder(scr, fit_i)
    ys = y.copy()
    ys[other] = 1 - ys[other]
    same = (enc2.params() == enc.params() and np.array_equal(enc2.codes(scr, fit_i), codes[fit_i])
            and np.array_equal(sql_rule(scr, fit_i, ys, fit_i), sql_rule(tab, fit_i, y, fit_i)))
    checks.append(C.check(run, "L7", int(same), "1", "PASS" if same else "FAIL",
                          "UNKNOWN mapping, encoded FIT matrix (hence scaler and one-hot) and SQL-rule rates unchanged "
                          "when all rows outside FIT are replaced"))
    checks.append(C.l8_resampling(run, True, [y[val_i], y[test_i]], [y[val_i], y[test_i]]))
    checks.append(C.l9_single_feature(run, codes[fit_i], y[fit_i], codes[val_i], y[val_i], P.F14, "validation"))
    aucs = []
    for seed in (1, 2, 3):
        yp = y.copy()
        yp[fit_i] = y[fit_i][np.random.default_rng(seed).permutation(len(fit_i))]
        m, _ = fit("R4", best["R4"], chosen["R4"], enc, tab, fit_i, yp)
        aucs.append(float(roc_auc_score(y[val_i], prob(m, enc, tab, val_i))))
    v = float(np.mean(aucs))
    checks.append(C.check("R/R4", "L10a", v, "0.45-0.55", "PASS" if 0.45 <= v <= 0.55 else "FAIL",
                          f"FIT labels shuffled by row, seeds 1-3, AUC on validation: {aucs}"))
    checks.append(C.check(run, "L10b", None, "", "NA", "not run for block R by the protocol"))
    miss = {c: int((tab[c] == "?").sum()) for c in P.CAT14}
    checks.append(C.l11_missing(run, codes[np.r_[seen, test_i]], miss))

    counts = {k: {"n": len(v_), "late": int(y[v_].sum()), "late_share": float(y[v_].mean())} for k, v_ in idx.items()}
    selection = {"positive_class": "late_72h", "features": P.F14, "categorical": P.CAT14, "numeric": P.NUM14,
                 "best_params": best, "tuning": tuning, "validation": val_info, "chosen_imbalance": chosen,
                 "primary_configs": {m: f"{m}_{chosen[m]}" for m in GRID}, "counts": counts,
                 "determinism_R4_val": {"max_abs_difference": det, "within_1e-6": det <= 1e-6},
                 "unknown_mapping_kept_levels": {c: len(v_) for c, v_ in enc.keep.items()},
                 "checks_before_test": checks, "env": C.env_info(), **timer.stamp()}
    C.write_json(C.OUT / "R_selection.json", selection)
    blocking = [c for c in checks if c["status"] == "FAIL" and c["check_id"] != "L10b"]
    if blocking and not C.SMOKE:
        sys.exit("checks FAILED before TEST scoring, nothing scored: " +
                 ", ".join(f"{c['run_id']} {c['check_id']}" for c in blocking))
    C.log("checks before TEST saved: " + ("all pass" if not blocking else "see file"))

    # ---- TEST, once
    scoring = C.Timer()
    size = tab.assignment_group.iloc[fit_i].value_counts()
    may = set(P.may_list_rows(tab, test_i).tolist())
    part = tab.iloc[test_i]
    preds = pd.DataFrame({
        "number": part.number.to_numpy(), "cluster": part.number.str[3:].astype(int).to_numpy(), "y": y[test_i],
        "opened": part.opened.dt.strftime("%Y-%m-%d %H:%M").to_numpy(), "priority": part.priority.to_numpy(),
        "day": part.day.dt.strftime("%Y-%m-%d").to_numpy(), "in_may_list": [int(i in may) for i in test_i],
        "location": part.location.to_numpy(),
        "group_fit_tickets": [int(size.get(g, 0)) if g != "?" else 0 for g in part.assignment_group]})
    preds["p_R2"] = sql_rule(tab, fit_i, y, test_i)
    majority = int(y[fit_i].mean() > 0.5)
    results = {}
    r2_train = sql_rule(tab, fit_i, y, fit_i)
    r2_val = sql_rule(tab, fit_i, y, val_i)
    thr2 = C.mcc_threshold(y[val_i], r2_val)
    results["R2"] = {"test": scores(y[test_i], preds.p_R2.to_numpy(), thr2, majority),
                     "test_at_0.5": scores(y[test_i], preds.p_R2.to_numpy(), None, majority),
                     "train": scores(y[fit_i], r2_train, thr2, majority),
                     "calibration_before": C.calibration(y[test_i], preds.p_R2.to_numpy()), "threshold": thr2}
    for key, (m, platt, thr) in models.items():
        pt = prob(m, enc, tab, test_i)
        pc = platt.predict_proba(enc.frame(tab, test_i))[:, 1]
        preds[f"p_{key}"] = pt
        preds[f"pc_{key}"] = pc
        pf = platt.predict_proba(enc.frame(tab, fit_i))[:, 1]
        results[key] = {"test": scores(y[test_i], pc, thr, majority),
                        "test_at_0.5": scores(y[test_i], pc, None, majority),
                        "train": scores(y[fit_i], pf, thr, majority),
                        "calibration_before": C.calibration(y[test_i], pt),
                        "calibration_after_platt": C.calibration(y[test_i], pc), "threshold": thr}
    for key, r in results.items():
        r["train_minus_test"] = {
            "pr_auc_minority": r["train"]["pr_auc_minority"] - r["test"]["pr_auc_minority"],
            "pr_auc_late": r["train"]["pr_auc_late"] - r["test"]["pr_auc_late"],
            "balanced_accuracy": r["train"]["balanced_accuracy"] - r["test"]["balanced_accuracy"]}
    baseline_all_late = scores(y[test_i], np.ones(len(test_i)), None, majority)
    C.write_csv_gz(C.OUT / "R_test_pred.csv.gz", preds)

    # ---- checks after scoring
    after = [C.l2_exact_duplicates(run, X_all, y, seen, test_i),
             C.l3_near_duplicates(run, X_all, num, seen, test_i, P.NUM14),
             C.l12_unseen(run, tab, P.CAT14, fit_i, test_i),
             C.check(run, "L13", int(len(results)), "7 configurations, one result each",
                     "PASS" if (C.OUT / "R_selection.json").exists() and len(results) == 7 else "FAIL",
                     "R_selection.json written before scoring; R2, R3 x 3 and R4 x 3 each scored once; R1 is an order "
                     "and R0 an expectation")]
    after += [C.l14_gap(f"R/{k}", r["train"]["pr_auc_minority"], r["test"]["pr_auc_minority"])
              for k, r in results.items()]
    C.write_json(C.OUT / "R_results.json", {
        "positive_class": "late_72h", "configs": results, "baseline_all_late": baseline_all_late,
        "primary": {"R2": "R2", "R3": selection["primary_configs"]["R3"], "R4": selection["primary_configs"]["R4"]},
        "counts": counts, "checks": checks + after, "env": C.env_info(), "scored_once_at": scoring.stamp(),
        **timer.stamp()})
    C.log(f"block R finished in {timer.stamp()['seconds']} s")


if __name__ == "__main__":
    main()
