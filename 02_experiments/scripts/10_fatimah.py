"""Block F: Fatimah, Tania, Meiriza 2025 (protocol section B). Writes raw/F_<run>.json and raw/F_<run>_pred.csv.gz."""
import time

import common as C
import numpy as np
import optuna
import pandas as pd
import populations as P
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
ALL4 = ["XGB", "DT", "RF", "LR"]
TWO = ["XGB", "LR"]
TRIALS = {"XGB": 20, "DT": 20, "RF": 8, "LR": 5}


def make(name, params=None, weight=None):
    p = dict(params or {})
    if name == "XGB":
        if weight is not None:
            p["scale_pos_weight"] = weight
        return XGBClassifier(random_state=42, n_jobs=C.N_JOBS, **p)
    if name == "DT":
        return DecisionTreeClassifier(random_state=42, **p)
    if name == "RF":
        return RandomForestClassifier(random_state=42, n_jobs=C.N_JOBS, **p)
    if weight is not None:
        p["class_weight"] = "balanced"
    return LogisticRegression(**p)


def space(name, t):
    if name == "XGB":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=100),
                "max_depth": t.suggest_int("max_depth", 3, 10),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": t.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0)}
    if name == "DT":
        return {"max_depth": t.suggest_int("max_depth", 3, 20),
                "min_samples_split": t.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)}
    if name == "RF":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 300, step=100),
                "max_depth": t.suggest_int("max_depth", 5, 20),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)}
    return {"C": t.suggest_float("C", 0.01, 10, log=True), "max_iter": 1000}


class Data:
    def __init__(self):
        d = C.load_log()
        self.columns = [c for c in d.columns if not c.endswith("_dt")]
        self.f = P.fatimah_population(d)
        f = self.f
        self.inc_code = f.number.str[3:].astype(int).to_numpy()
        self.num = f.number.to_numpy()
        self.y = {"sla": C.smoke_labels(f.y_sla.to_numpy(), f.number),
                  "72h": C.smoke_labels(f.y_72h.to_numpy(), f.number)}
        opened, resolved, closed = f.opened_at_dt.to_numpy(), f.resolved_at_dt.to_numpy(), f.closed_at_dt.to_numpy()
        h72 = opened + np.timedelta64(72, "h")
        self.row_time = f.sys_updated_at_dt.to_numpy()
        self.known_at = {"sla": np.maximum(resolved, closed), "72h": h72}           # label of a training row
        self.answer_at = {"sla": np.maximum(resolved, closed), "72h": np.minimum(resolved, h72)}  # for L5
        self.inc = P.fatimah_incidents(f)
        self.fig2 = P.csv_order(f, P.FIG2)
        self.text17 = P.csv_order(f, P.TEXT17)


def split(D, kind, y, seed):
    """Return (learn rows, validation rows or None, test rows)."""
    n = len(D.f)
    rows = np.arange(n)
    if kind == "row":
        tr, te = train_test_split(rows, test_size=0.2, stratify=y, random_state=seed)
        return tr, None, te
    nums = D.inc.index.str[3:].astype(int).to_numpy()      # integer incident codes (string matching is very slow)
    first = pd.Series(y).groupby(D.num, sort=False).first().reindex(D.inc.index).to_numpy()
    opened = D.inc.opened.to_numpy()
    closed = D.inc.closed.to_numpy()
    may = (opened >= np.datetime64(C.CUT_MAY)) & (opened < np.datetime64(C.CUT_JUNE))
    in_rows = lambda ids: np.flatnonzero(np.isin(D.inc_code, ids))
    if kind in ("incident", "incident_val"):
        tr, te = train_test_split(np.arange(len(nums)), test_size=0.2, stratify=first, random_state=seed)
        if kind == "incident":
            return in_rows(nums[tr]), None, in_rows(nums[te])
        fit, val = train_test_split(tr, test_size=0.2, stratify=first[tr], random_state=seed)
        return in_rows(nums[fit]), in_rows(nums[val]), in_rows(nums[te])
    if kind == "time":
        tr = (opened < np.datetime64(C.CUT_MAY)) & (closed < np.datetime64(C.CUT_MAY))
        return in_rows(nums[tr]), None, in_rows(nums[may])
    # G4: train = incidents opened before 28 April, event rows before 1 May; validation = latest 20% by opening time
    tr_ids = np.flatnonzero(opened < np.datetime64("2016-04-28"))
    tr_ids = tr_ids[np.argsort(opened[tr_ids], kind="stable")]
    val = tr_ids[int(round(len(tr_ids) * 0.8)):]
    val_start = opened[val].min()
    fit = tr_ids[opened[tr_ids] < val_start - np.timedelta64(72, "h")]
    before_may = D.row_time < np.datetime64(C.CUT_MAY)
    keep = lambda ids: np.flatnonzero(np.isin(D.inc_code, nums[ids]) & before_may)
    return keep(fit), keep(val), in_rows(nums[may])


def resample(X, y, imb):
    if imb == "smote":
        return SMOTE(k_neighbors=5, random_state=42).fit_resample(X, y)
    return X, y


def weight_of(y, imb):
    return float((y == 0).sum() / max((y == 1).sum(), 1)) if imb == "weight" else None


def fit_model(name, X, y, imb, params=None):
    Xr, yr = resample(X, y, imb)
    sc = StandardScaler().fit(Xr)
    m = make(name, params, weight_of(y, imb))
    m.fit(sc.transform(Xr), yr)
    return m, sc, yr


def tune(name, X, y, imb):
    """Optuna on a stratified 20% row hold-out of train; SMOTE only inside the other 80%."""
    ia, ib = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    Xr, yr = resample(X[ia], y[ia], imb)
    sc = StandardScaler().fit(Xr)
    Xr, Xh = sc.transform(Xr), sc.transform(X[ib])
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))

    def objective(t):
        m = make(name, space(name, t))
        m.fit(Xr, yr)
        return roc_auc_score(y[ib], m.predict_proba(Xh)[:, 1])

    study.optimize(objective, n_trials=2 if C.SMOKE else TRIALS[name])
    best = study.best_trial
    params = dict(best.params)
    if name == "LR":
        params["max_iter"] = 1000
    return params, {"best_value_holdout_auc": best.value,
                    "trials": [{"params": t.params, "value": t.value} for t in study.trials]}


class Selector:
    def __init__(self, frame, cols, y):
        self.enc = C.Encoder(frame, cols, np.arange(len(frame)))
        X = self.enc.transform(frame)
        sm = SelectFromModel(RandomForestClassifier(random_state=42, n_jobs=C.N_JOBS), threshold="mean").fit(X, y)
        self.importances = sm.estimator_.feature_importances_
        self.chosen = [c for c, k in zip(cols, sm.get_support()) if k]


def run(D, rid, *, kind, features, label="sla", enc_fit="all", imb="smote", models=TWO, seed=42, tuned=False,
        val_thr=False, selected_from=None, l10a=False, l10b=False, base_pred=None):
    out_json = C.OUT / f"F_{rid}.json"
    if out_json.exists() and not C.SMOKE:
        C.log(f"F_{rid}: already done, skipped")
        return
    timer = C.Timer()
    f, y = D.f, D.y[label]
    checks, selector_info = [], None
    if selected_from is not None:
        sel = Selector(f, selected_from, y)
        features = sel.chosen
        selector_info = {"candidates": selected_from, "chosen": sel.chosen,
                         "importances": dict(zip(selected_from, sel.importances))}
    learn, val, test = split(D, kind, y, seed)
    train_side = learn if val is None else np.concatenate([learn, val])
    every = np.arange(len(f))
    enc = C.Encoder(f, features, every if enc_fit == "all" else learn)
    X = enc.transform(f)
    yl, yt = y[learn], y[test]
    assert set(np.unique(yl)) == {0, 1}

    preds = pd.DataFrame({"row": f.row.to_numpy()[test], "cluster": D.inc_code[test], "y": yt})
    result = {"run_id": f"F-{rid}", "block": "F", "positive_class": "sla_met" if label == "sla" else "late_72h",
              "config": {"split": kind, "features": features, "label": label, "encoder_fit": enc_fit,
                         "imbalance": imb, "seed": seed, "tuned": tuned, "threshold": "validation MCC" if val_thr
                         else "0.5"},
              "selector": selector_info, "models": {}}
    y_res = None
    major = int(np.mean(yl) > 0.5)
    for name in models:
        t0 = time.time()
        params, tuning = None, None
        if tuned:
            params, tuning = tune(name, X[learn], yl, imb)
        model, sc, y_res = fit_model(name, X[learn], yl, imb, params)
        prob = lambda rows: model.predict_proba(sc.transform(X[rows]))[:, 1]
        p_test, p_learn = prob(test), prob(learn)
        preds[f"p_{name}"] = p_test
        m = {"params": params, "tuning": tuning,
             "test": C.clf_metrics(yt, p_test, majority=major),
             "train": C.clf_metrics(yl, p_learn, majority=major),
             "calibration_before": C.calibration(yt, p_test)}
        if val is not None:
            p_val = prob(val)
            thr = C.mcc_threshold(y[val], p_val)
            platt = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(sc.transform(X[val]), y[val])
            pc = platt.predict_proba(sc.transform(X[test]))[:, 1]
            preds[f"pc_{name}"] = pc
            m["threshold_from_validation"] = thr
            m["test_at_val_threshold"] = C.clf_metrics(yt, p_test, thr=thr, majority=major)
            m["train_at_val_threshold"] = C.clf_metrics(yl, p_learn, thr=thr, majority=major)
            m["validation_pr_auc_minority"] = C.clf_metrics(y[val], p_val)["pr_auc_minority"]
            m["calibration_after_platt"] = C.calibration(yt, pc)
        key = "test_at_val_threshold" if val is not None else "test"
        trk = "train_at_val_threshold" if val is not None else "train"
        pa, pb = m["train"]["pr_auc_minority"], m["test"]["pr_auc_minority"]
        m["train_minus_test"] = {
            "pr_auc_minority": None if pa is None or pb is None else pa - pb,
            "balanced_accuracy": m[trk]["balanced_accuracy"] - m[key]["balanced_accuracy"]}
        m["seconds"] = round(time.time() - t0, 2)
        result["models"][name] = m
        checks.append(C.l14_gap(f"F-{rid}/{name}", m["train"]["pr_auc_minority"], m["test"]["pr_auc_minority"]))

    cnt = lambda rows: {"n": len(rows), "class1": int(y[rows].sum()), "share_class1": float(y[rows].mean()),
                        "incidents": int(len(np.unique(D.num[rows])))}
    result["counts"] = {"train": cnt(learn), "validation": cnt(val) if val is not None else None, "test": cnt(test),
                        "train_after_resampling": {"n": len(y_res), "class1": int(y_res.sum()),
                                                   "share_class1": float(y_res.mean())}}

    # ---- checks
    r = f"F-{rid}"
    raw = f[features]
    checks.append(C.l1_same_incident(r, D.num, train_side, test))
    checks.append(C.l2_exact_duplicates(r, raw, y, train_side, test))
    checks.append(C.l3_near_duplicates(r, raw, D.num, train_side, test, C.COUNT_COLS + ["opened_at"]))
    checks.append(C.l4_label_time(r, D.known_at[label][train_side], D.row_time[test]))
    checks.append(C.l5_known_answer(r, int((D.row_time[test] >= D.answer_at[label][test]).sum()), len(test)))
    checks.append(C.l6_posthoc(r, [c for c in features if c in
                                   ("closed_code", "closed_at", "resolved_at", "resolved_by", "made_sla")]))
    other = np.setdiff1d(every, learn)
    scr = C.scramble(f, other, features)
    enc2 = C.Encoder(scr, features, every if enc_fit == "all" else learn)
    same = enc2.params() == enc.params() and np.array_equal(enc2.transform(scr, learn), X[learn])
    detail = "encoder classes and encoded training matrix (hence the scaler) unchanged when all non-training rows are replaced"
    if selector_info is not None:
        ys = y.copy()
        ys[other] = 1 - ys[other]
        sel2 = Selector(C.scramble(f, other, selected_from), selected_from, ys)
        same_sel = np.allclose(sel2.importances, [selector_info["importances"][c] for c in selected_from])
        same = same and same_sel
        detail += f"; feature selector (fitted on the whole data) unchanged: {bool(same_sel)}"
    checks.append(C.check(r, "L7", int(same), "1", "PASS" if same else "FAIL", detail))
    checks.append(C.l8_resampling(r, imb == "smote", [y[test]], [preds.y.to_numpy()]))
    ev = val if val is not None else test
    checks.append(C.l9_single_feature(r, X[learn], yl, X[ev], y[ev], features,
                                      "validation" if val is not None else "test"))
    if l10a:
        for name in models:
            aucs = []
            for s in (1, 2, 3):
                ys = yl[np.random.default_rng(s).permutation(len(yl))]
                model, sc, _ = fit_model(name, X[learn], ys, imb)
                aucs.append(float(roc_auc_score(yt, model.predict_proba(sc.transform(X[test]))[:, 1])))
            v = float(np.mean(aucs))
            checks.append(C.check(f"{r}/{name}", "L10a", v, "0.40-0.60", "PASS" if 0.40 <= v <= 0.60 else "FAIL",
                                  f"training labels shuffled by row, seeds 1-3, test AUC: {aucs}"))
    else:
        checks.append(C.check(r, "L10a", None, "", "NA", "protocol runs it for F-C0 and F-G4 only"))
    if l10b:
        aucs = {n: [] for n in models}
        first = pd.Series(y).groupby(D.num, sort=False).first().reindex(D.inc.index)
        for s in C.SEEDS:
            yp = pd.Series(first.to_numpy()[np.random.default_rng(s).permutation(len(first))], index=first.index)
            yp = yp.reindex(D.num).to_numpy()
            a, _, b = split(D, kind, yp, s)
            for name in models:
                model, sc, _ = fit_model(name, X[a], yp[a], imb)
                aucs[name].append(float(roc_auc_score(yp[b], model.predict_proba(sc.transform(X[b]))[:, 1])))
        for name in models:
            v = float(np.mean(aucs[name]))
            checks.append(C.check(f"{r}/{name}", "L10b", v, "<= 0.60", "PASS" if v <= 0.60 else "FAIL",
                                  f"labels permuted between incidents before the split, seeds {C.SEEDS}, AUC: {aucs[name]}"))
    else:
        checks.append(C.check(r, "L10b", None, "", "NA", "protocol runs it for F-C0, F-B1 and F-B4 only"))
    miss = {c: int((f[c] == "?").sum()) for c in features}
    checks.append(C.l11_missing(r, X[np.concatenate([train_side, test])], miss))
    checks.append(C.l12_unseen(r, f, [c for c in features if c not in C.COUNT_COLS], learn, test))
    checks.append(C.check(r, "L13", None, "", "NA", "single scoring of the test set applies to block R"))
    result["checks"] = checks
    if base_pred is not None and not C.SMOKE:
        other_p = pd.read_csv(base_pred)
        diff = float(np.abs(other_p.p_XGB.to_numpy() - preds.p_XGB.to_numpy()).max())
        result["determinism"] = {"compared_with": base_pred.name, "max_abs_difference_XGB": diff,
                                 "within_1e-6": diff <= 1e-6}
    result["env"] = C.env_info()
    result.update(timer.stamp())
    C.write_csv_gz(C.OUT / f"F_{rid}_pred.csv.gz", preds)
    C.write_json(out_json, result)
    C.log(f"F_{rid}: done in {result['seconds']} s")


def main():
    C.keep_awake()
    start = C.Timer()
    D = Data()
    fig2 = D.fig2
    drop = lambda *cols: [c for c in fig2 if c not in cols]
    # ---- phase A
    run(D, "A1-s42", kind="row", features=fig2, models=ALL4, tuned=True)
    for s in C.SEEDS:
        run(D, f"A2-s{s}", kind="row", features=fig2, models=ALL4, seed=s)
    run(D, "A3-s42", kind="row", features=None, selected_from=D.text17, models=ALL4)
    # ---- phase B: one change at a time against C0
    run(D, "C0-s42", kind="row", features=fig2, l10a=True, l10b=True, base_pred=C.OUT / "F_A2-s42_pred.csv.gz")
    for s in C.SEEDS:
        run(D, f"B1-s{s}", kind="incident", features=fig2, seed=s, l10b=(s == 42))
    run(D, "B2-s42", kind="time", features=fig2)
    run(D, "B3-s42", kind="row", features=drop("closed_code"))
    run(D, "B4-s42", kind="row", features=drop("opened_at"), l10b=True)
    run(D, "B5-s42", kind="row", features=fig2, label="72h")
    run(D, "B6-s42", kind="row", features=fig2, enc_fit="train")
    run(D, "B7-s42", kind="row", features=fig2, imb="none")
    run(D, "B8-s42", kind="row", features=fig2, imb="weight")
    # ---- cumulative path
    g = dict(kind="incident_val", enc_fit="train", val_thr=True)
    for s in C.SEEDS:
        run(D, f"G1-s{s}", features=drop("opened_at"), seed=s, **g)
    for s in C.SEEDS:
        run(D, f"G2-s{s}", features=drop("opened_at", "closed_code"), seed=s, **g)
        run(D, f"G2none-s{s}", features=drop("opened_at", "closed_code"), seed=s, imb="none", **g)
        run(D, f"G2weight-s{s}", features=drop("opened_at", "closed_code"), seed=s, imb="weight", **g)
    for s in C.SEEDS:
        run(D, f"G3-s{s}", features=drop("opened_at", "closed_code"), label="72h", seed=s, **g)
    run(D, "G4-s42", kind="time_g4", features=drop("opened_at", "closed_code"), label="72h", enc_fit="train",
        val_thr=True, l10a=True)
    C.log(f"block F finished in {start.stamp()['seconds']} s")


if __name__ == "__main__":
    main()
