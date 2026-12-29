"""Block S: Caturkusuma et al. 2025, resolution-duration regression (protocol section C).
Writes raw/S_<run>.json and raw/S_<run>_pred.csv.gz."""
import time

import common as C
import numpy as np
import pandas as pd
import populations as P
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, learning_curve, train_test_split

POSTHOC_PARTS = ("closed_at__", "resolved_at__", "sys_updated_at__")
POSTHOC_COLS = ["sys_updated_by", "made_sla", "closed_code", "resolved_by"]
COUNTS = ["reassignment_count", "reopen_count"]


def reg_metrics(y, p):
    e = p - y
    return {"n": len(y), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "median_ae": float(np.median(np.abs(e)))}


def target_stats(y):
    return {"n": len(y), "mean": float(y.mean()), "median": float(np.median(y)), "sd_ddof0": float(y.std()),
            "skew": float(pd.Series(y).skew()), "max": float(y.max())}


def arithmetic(c, rows, end):
    """No-learning baseline: difference of the year/month/day/hour parts of the end time and opened_at."""
    a = c[end + "_dt"].fillna(c.closed_at_dt).iloc[rows].dt.floor("h")
    b = c.opened_at_dt.iloc[rows].dt.floor("h")
    return ((a - b).dt.total_seconds() / 3600).to_numpy()


def is_posthoc(f):
    return f.startswith(POSTHOC_PARTS) or f in POSTHOC_COLS


class Data:
    def __init__(self):
        d = C.load_log()
        self.c = P.sinkron_population(d)
        self.tab = P.reference_table(d)
        self.code = self.c.number.str[3:].astype(int).to_numpy()


def save(rid, result, preds, timer):
    result["env"] = C.env_info()
    result.update(timer.stamp())
    if preds is not None:
        C.write_csv_gz(C.OUT / f"S_{rid}_pred.csv.gz", preds)
    C.write_json(C.OUT / f"S_{rid}.json", result)
    C.log(f"S_{rid}: done in {result['seconds']} s")


def done(rid):
    if (C.OUT / f"S_{rid}.json").exists() and not C.SMOKE:
        C.log(f"S_{rid}: already done, skipped")
        return True
    return False


def evaluate(rid, result, X, y, raw, train, test, numbers, code, row_no, known, pred_time, row_time, answer_at,
             used_posthoc, l7, unseen_cols, raw_missing, time_cols, rf_args, arith_end, c, seed):
    """Fit the forest, score, run L1-L14."""
    t0 = time.time()
    r = f"S-{rid}"
    ys = C.smoke_labels(y)
    model = RandomForestRegressor(random_state=42, n_jobs=C.N_JOBS, **rf_args).fit(X[train], ys[train])
    p_test, p_train = model.predict(X[test]), model.predict(X[train])
    yt, yr = ys[test], ys[train]
    med = float(np.median(yr))
    preds = pd.DataFrame({"row": row_no[test], "cluster": code[test], "y": yt, "p_RF": p_test,
                          "p_median": med})
    result["test"] = reg_metrics(yt, p_test)
    result["train"] = reg_metrics(yr, p_train)
    base = reg_metrics(yt, np.full(len(test), med))
    result["baseline_train_median"] = {"median_h": med, **base}
    result["mae_ratio_to_median_baseline"] = result["test"]["mae"] / base["mae"]
    if arith_end is not None:
        a = arithmetic(c, test, arith_end)
        preds["p_arithmetic"] = a
        result["baseline_arithmetic"] = {"end_column": arith_end, **reg_metrics(yt, a)}
    result["target"] = {"train": target_stats(yr), "test": target_stats(yt)}
    q = np.array_split(np.argsort(yt, kind="stable"), 5)
    result["mae_by_target_quintile"] = [{"quintile": i + 1, "n": len(ix), "min_h": float(yt[ix].min()),
                                         "max_h": float(yt[ix].max()),
                                         "mae": float(np.abs(p_test[ix] - yt[ix]).mean()),
                                         "mae_median_baseline": float(np.abs(med - yt[ix]).mean())}
                                        for i, ix in enumerate(q)]
    names = list(raw.columns)
    imp = sorted(zip(names, model.feature_importances_), key=lambda z: -z[1])
    result["feature_importance_top10"] = [[k, float(v)] for k, v in imp[:10]]
    result["counts"] = {"train": len(train), "test": len(test), "features": len(names)}

    checks = [C.l1_same_incident(r, numbers, train, test),
              C.l2_exact_duplicates(r, raw, y, train, test),
              C.l3_near_duplicates(r, raw, numbers, train, test, time_cols),
              C.l4_label_time(r, known[train], pred_time[test]),
              C.l5_known_answer(r, int((row_time[test] >= answer_at[test]).sum()), len(test)),
              C.l6_posthoc(r, used_posthoc), l7,
              C.check(r, "L8", None, "", "NA", "regression, no resampling"),
              C.check(r, "L9", None, "", "NA", "AUC scan defined for classification"),
              C.check(r, "L10a", None, "", "NA", "not run for block S by the protocol"),
              C.check(r, "L10b", None, "", "NA", "not run for block S by the protocol"),
              C.l11_missing(r, X[np.concatenate([train, test])], raw_missing),
              C.l12_unseen(r, raw, unseen_cols, train, test),
              C.check(r, "L13", None, "", "NA", "single scoring of the test set applies to block R"),
              C.check(r, "L14", None, "<= 0.10", "NA",
                      f"PR-AUC undefined for regression; MAE train {result['train']['mae']:.4f} h, "
                      f"test {result['test']['mae']:.4f} h")]
    result["checks"] = checks
    result["seed"] = seed
    result["fit_seconds"] = round(time.time() - t0, 2)
    return preds


def run(D, rid, *, drop_posthoc=(), keep_posthoc_all=True, target="closed_at", split="random", fit="all",
        seed=42, rf_args=None):
    """One variant of the paper's setup. drop_posthoc: 'T1' or 'T2'."""
    if done(rid):
        return
    timer = C.Timer()
    c = D.c
    if target == "resolved_at":
        c = c[c.resolved_at_dt.notna()].reset_index(drop=True)
    n = len(c)
    rows = np.arange(n)
    y = ((c[target + "_dt"] - c.opened_at_dt).dt.total_seconds() / 3600).to_numpy()
    if split == "random":
        train, test = train_test_split(rows, test_size=0.2, random_state=seed)
    else:
        train = np.flatnonzero(((c.opened_at_dt < C.CUT_MAY) & (c.closed_at_dt < C.CUT_MAY)).to_numpy())
        test = np.flatnonzero(((c.opened_at_dt >= C.CUT_MAY) & (c.opened_at_dt < C.CUT_JUNE)).to_numpy())
    fit_rows = rows if fit == "all" else train
    base, parts = P.sinkron_columns(c)
    feats = base + parts
    if "T1" in drop_posthoc:
        feats = [f for f in feats if not f.startswith(("closed_at__", "sys_updated_at__"))]
    if "T2" in drop_posthoc:
        feats = [f for f in feats if not is_posthoc(f)]

    def prepare(frame):
        X_all, fills = P.sinkron_frame(frame, None if fit == "all" else train)
        X_all = X_all[feats]
        enc = C.Encoder(X_all, feats, fit_rows, counts=COUNTS + parts)
        return X_all, fills, enc

    Xf, fills, enc = prepare(c)
    X = enc.transform(Xf)
    # L7: replace every non-training row, refit, compare what was learned
    other = np.setdiff1d(rows, train)
    scr = c.copy()
    cat_cols = [col for col in base if col not in COUNTS]
    s = C.scramble(c, other, cat_cols + COUNTS, counts=COUNTS)
    for col in s.columns:
        scr[col] = s[col]
    Xf2, fills2, enc2 = prepare(scr)
    same = fills2 == fills and enc2.params() == enc.params() and np.array_equal(enc2.transform(Xf2, train), X[train])
    l7 = C.check(f"S-{rid}", "L7", int(same), "1", "PASS" if same else "FAIL",
                 "imputation modes, encoder classes and encoded training matrix unchanged when all non-training rows "
                 "are replaced")
    known = c[target + "_dt"].to_numpy()
    result = {"run_id": f"S-{rid}", "block": "S",
              "config": {"features": feats, "target": f"{target} - opened_at (hours)", "split": split,
                         "imputation_encoder_fit": fit, "seed": seed, "rf_args": rf_args or {},
                         "imputation_modes": fills}}
    arith_end = target if f"{target}__hour" in feats else None
    preds = evaluate(rid, result, X, y, Xf, train, test, c.number.to_numpy(), c.number.str[3:].astype(int).to_numpy(),
                     c.row.to_numpy(), known, c.opened_at_dt.to_numpy(), c.sys_updated_at_dt.to_numpy(), known,
                     [f for f in feats if is_posthoc(f)], l7, [col for col in feats if col in cat_cols],
                     {col: int((c[col] == "?").sum()) for col in base if col in feats}, parts + COUNTS,
                     rf_args or {}, arith_end, c, seed)
    save(rid, result, preds, timer)


def run_u3(D):
    rid = "U3-s42"
    if done(rid):
        return
    timer = C.Timer()
    tab = D.tab
    cut = C.CUT_MAY
    train = np.flatnonzero(((tab.opened < cut) & (tab.resolved < cut)).to_numpy())
    test = P.window(tab, *P.SPLITS_R["TEST"])
    every = np.arange(len(tab))
    enc = P.UnknownEncoder(tab, train)
    X = enc.codes(tab, every)
    scr = tab.copy()
    other = np.setdiff1d(every, train)
    s = C.scramble(tab.astype({c: str for c in P.NUM14}), other, P.CAT14, counts=[])
    for col in P.CAT14:
        scr[col] = s[col]
    enc2 = P.UnknownEncoder(scr, train)
    same = enc2.params() == enc.params() and np.array_equal(enc2.codes(scr, train), X[train])
    l7 = C.check(f"S-{rid}", "L7", int(same), "1", "PASS" if same else "FAIL",
                 "UNKNOWN mapping and encoded training matrix unchanged when all non-training rows are replaced")
    raw = tab[P.F14]
    y = tab.duration_h.to_numpy()
    result = {"run_id": f"S-{rid}", "block": "S",
              "config": {"features": P.F14, "target": "resolved_at - opened_at (hours)",
                         "split": "R population: trained on tickets opened and resolved before 1 May, tested on the "
                                  "R test set", "imputation_encoder_fit": "train", "seed": 42, "rf_args": {}}}
    t = tab.t.to_numpy()
    preds = evaluate(rid, result, X, y, raw, train, test, tab.number.to_numpy(),
                     tab.number.str[3:].astype(int).to_numpy(), np.arange(len(tab)), tab.resolved.to_numpy(), t, t,
                     tab.resolved.to_numpy(), [], l7, P.CAT14, {c: int((tab[c] == "?").sum()) for c in P.CAT14},
                     P.NUM14, {}, None, None, 42)
    save(rid, result, preds, timer)


def run_curve(D):
    rid = "A3-s42"
    if done(rid):
        return
    timer = C.Timer()
    c = D.c
    base, parts = P.sinkron_columns(c)
    Xf, _ = P.sinkron_frame(c)
    Xf = Xf[base + parts]
    X = C.Encoder(Xf, base + parts, np.arange(len(c)), counts=COUNTS + parts).transform(Xf)
    y = C.smoke_labels(c.hours.to_numpy())
    sizes = np.linspace(0.1, 1, 3 if C.SMOKE else 5)
    n, tr, te = learning_curve(RandomForestRegressor(random_state=42, n_jobs=C.N_JOBS), X, y,
                               cv=KFold(n_splits=5, shuffle=False), shuffle=False, train_sizes=sizes,
                               scoring="neg_root_mean_squared_error")
    result = {"run_id": f"S-{rid}", "block": "S", "descriptive_only": True,
              "config": {"cv": "5 folds, no shuffling", "train_sizes": sizes.tolist()},
              "train_sizes": n.tolist(), "train_rmse_folds": (-tr).tolist(), "validation_rmse_folds": (-te).tolist(),
              "train_rmse_mean": (-tr).mean(axis=1).tolist(), "validation_rmse_mean": (-te).mean(axis=1).tolist(),
              "checks": [C.check(f"S-{rid}", f"L{i}", None, "", "NA", "descriptive learning curve, not scored")
                         for i in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10a", "10b", "11", "12", "13", "14"]]}
    save(rid, result, None, timer)


def main():
    C.keep_awake()
    start = C.Timer()
    D = Data()
    for s in C.SEEDS:
        run(D, f"A1-s{s}", seed=s)
    run(D, "A2-s42", rf_args={"max_features": 1 / 3})
    run_curve(D)
    run(D, "T1-s42", drop_posthoc=("T1",))
    run(D, "T2-s42", drop_posthoc=("T2",))
    run(D, "T3-s42", target="resolved_at")
    run(D, "T4-s42", split="time")
    run(D, "T5-s42", fit="train")
    run(D, "U1-s42", drop_posthoc=("T2",), fit="train")
    run(D, "U2-s42", drop_posthoc=("T2",), fit="train", split="time")
    run_u3(D)
    C.log(f"block S finished in {start.stamp()['seconds']} s")


if __name__ == "__main__":
    main()
