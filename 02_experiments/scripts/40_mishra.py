"""Block M (optional): Mishra et al. 2026, reproduced from the published package's CSV (protocol section E).
No code from the package is executed; its feature list, preprocessing and model settings are rewritten here.
Writes raw/M_<run>.json and raw/M_<run>_pred.csv.gz."""
import time

import common as C
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CSV = C.DATA / "mishra" / "csv" / "travistorrent_100k_all_features.csv"
PRE_BUILD = """git_diff_src_churn gh_diff_files_added gh_diff_files_deleted gh_diff_files_modified gh_diff_src_files
gh_diff_doc_files gh_diff_other_files gh_sloc gh_num_commits_on_files_touched code_churn_rate files_changed_total
commit_frequency tr_build_number gh_diff_tests_added gh_diff_tests_deleted gh_test_lines_per_kloc
gh_test_cases_per_kloc gh_asserts_cases_per_kloc gh_team_size gh_num_commit_comments total_comments comment_density
core_team_contribution gh_project_name gh_lang git_branch gh_repo_age gh_repo_num_commits project_maturity_days
commit_volume build_hour build_day_of_week build_month build_is_weekend""".split()
TYPE1 = ["tr_status", "tr_log_status", "tr_log_bool_tests_failed"]
TYPE2_TAXONOMY = """tr_duration tr_log_buildduration tr_log_setup_time build_time_minutes setup_time_minutes
build_efficiency tr_log_bool_tests_ran tr_log_num_tests_ok tr_log_num_tests_run tr_log_num_tests_skipped
tr_log_num_test_suites_run tr_log_num_test_suites_ok test_success_rate test_coverage_delta quality_score""".split()
TYPE2_SAME_SOURCE = """tr_log_testduration test_pass_rate test_suite_success_rate test_execution_time_min
build_duration_minutes quality_score tr_log_num_tests_failed tr_log_num_test_suites_failed""".split()
TIME_AND_COUNT = """build_hour build_day_of_week build_month build_is_weekend gh_repo_age project_maturity_days
tr_build_number gh_num_commits_on_files_touched gh_num_commit_comments total_comments gh_repo_num_commits
commit_volume files_changed_total gh_diff_files_added gh_diff_files_deleted gh_diff_files_modified gh_diff_src_files
gh_diff_doc_files gh_diff_other_files gh_diff_tests_added gh_diff_tests_deleted gh_team_size""".split()
CUT_BUILD = 1124684


def make(name, paper_rf=False):
    if name == "RF" and paper_rf:
        return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=10, min_samples_leaf=4,
                                      class_weight="balanced", random_state=42, n_jobs=C.N_JOBS)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=C.N_JOBS)
    if name == "LR":
        return LogisticRegression(max_iter=1000, random_state=42)
    return GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)


class Prep:
    """Label encoding of text columns, median imputation, removal of constant columns, all fitted on `fit`."""

    def __init__(self, frame, cols, fit):
        self.text = [c for c in cols if frame[c].dtype == object]
        self.classes = {c: np.sort(pd.unique(frame[c].astype(str).to_numpy()[fit])) for c in self.text}
        X = self._encode(frame, cols)
        self.median = X.iloc[fit].median(numeric_only=True)
        X = X.fillna(self.median).fillna(0)
        var = X.iloc[fit].var()
        self.cols = list(var[var > 0].index)
        self.all = list(cols)

    def _encode(self, frame, cols):
        X = frame[cols].copy()
        for c in self.text:
            X[c] = pd.Categorical(X[c].astype(str), categories=self.classes[c]).codes
        return X.astype(np.float64)

    def transform(self, frame):
        return self._encode(frame, self.all).fillna(self.median).fillna(0)[self.cols]

    def same(self, other):
        return (self.cols == other.cols and self.median.equals(other.median)
                and all(np.array_equal(self.classes[c], other.classes[c]) for c in self.text))


def split(d, y, kind, seed):
    rows = np.arange(len(d))
    bid = d.tr_build_id.to_numpy()
    if kind == "row":
        return train_test_split(rows, test_size=0.2, stratify=y, random_state=seed)
    if kind == "build":
        first = pd.Series(y).groupby(bid, sort=False).first()
        a, b = train_test_split(first.index.to_numpy(), test_size=0.2, stratify=first.to_numpy(), random_state=seed)
        return np.flatnonzero(np.isin(bid, a)), np.flatnonzero(np.isin(bid, b))
    tr, te = np.flatnonzero(bid < CUT_BUILD), np.flatnonzero(bid >= CUT_BUILD)
    if kind == "time_build":                                    # one row per build, the first in the file
        first = ~pd.Series(bid).duplicated().to_numpy()
        tr, te = tr[first[tr]], te[first[te]]
    return tr, te


def run(d, y, rid, *, cols, kind="row", seed=42, models=("RF",), paper_rf=False, fit="all", l10b=False,
        posthoc=()):
    out = C.OUT / f"M_{rid}.json"
    if out.exists() and not C.SMOKE:
        C.log(f"M_{rid}: already done, skipped")
        return
    timer = C.Timer()
    r = f"M-{rid}"
    every = np.arange(len(d))
    tr, te = split(d, y, kind, seed)
    fit_rows = every if fit == "all" else tr
    prep = Prep(d, cols, fit_rows)
    Xf = prep.transform(d)
    X = Xf.to_numpy()
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    bid = d.tr_build_id.to_numpy()
    preds = pd.DataFrame({"row": te, "cluster": bid[te], "y": y[te]})
    result = {"run_id": r, "block": "M", "positive_class": "build_passed",
              "config": {"split": kind, "seed": seed, "features": prep.cols, "preprocessing_fit": fit,
                         "rf_from_paper_page_8": paper_rf, "constant_columns_removed":
                             [c for c in cols if c not in prep.cols]}, "models": {}}
    major = int(y[tr].mean() > 0.5)
    checks = []
    for name in models:
        t0 = time.time()
        m = make(name, paper_rf).fit(Xtr, y[tr])
        p, pt = m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1]
        preds[f"p_{name}"] = p
        res = {"test": C.clf_metrics(y[te], p, majority=major), "train": C.clf_metrics(y[tr], pt, majority=major),
               "calibration_before": C.calibration(y[te], p), "seconds": round(time.time() - t0, 2)}
        a, b = res["train"]["pr_auc_minority"], res["test"]["pr_auc_minority"]
        res["train_minus_test"] = {
            "pr_auc_minority": None if a is None or b is None else a - b,
            "balanced_accuracy": res["train"]["balanced_accuracy"] - res["test"]["balanced_accuracy"]}
        result["models"][name] = res
        checks.append(C.l14_gap(f"{r}/{name}", a, b))
    result["counts"] = {k: {"n": len(ix), "passed_share": float(y[ix].mean()), "builds": int(len(np.unique(bid[ix])))}
                        for k, ix in (("train", tr), ("test", te))}
    raw = d[prep.cols]
    checks.append(C.l1_same_incident(r, bid, tr, te))
    checks.append(C.l2_exact_duplicates(r, raw, y, tr, te))
    checks.append(C.l3_near_duplicates(r, raw, bid, tr, te, TIME_AND_COUNT))
    lo, hi = int(bid[tr].max()), int(bid[te].min())
    checks.append(C.check(r, "L4", lo - hi, "<= 0", "PASS" if lo <= hi else "FAIL",
                          f"build id used as the order of time (the file has no full timestamp): latest training build "
                          f"{lo}, earliest test build {hi}"))
    checks.append(C.check(r, "L5", None, "", "NA", "no per-row prediction time in this file"))
    checks.append(C.l6_posthoc(r, [c for c in prep.cols if c in posthoc]))
    other = np.setdiff1d(every, tr)
    scr = d[cols].copy()
    for c in cols:
        v = scr[c].to_numpy().copy()
        v[other] = np.char.add(v[other].astype(str), "#x").astype(object) if c in prep.text else v[other] * 3 + 1000
        scr[c] = v
    prep2 = Prep(scr, cols, every if fit == "all" else tr)
    same = prep2.same(prep) and np.array_equal(prep2.transform(scr).to_numpy()[tr], X[tr])
    checks.append(C.check(r, "L7", int(same), "1", "PASS" if same else "FAIL",
                          "encoder classes, medians, kept columns and encoded training matrix unchanged when all "
                          "non-training rows are replaced"))
    checks.append(C.check(r, "L8", None, "", "NA", "no resampling"))
    checks.append(C.l9_single_feature(r, X[tr], y[tr], X[te], y[te], prep.cols, "test"))
    checks.append(C.check(r, "L10a", None, "", "NA", "not run for block M by the protocol"))
    if l10b:
        aucs = []
        first = pd.Series(y).groupby(bid, sort=False).first()
        for s in C.SEEDS:
            yp = pd.Series(first.to_numpy()[np.random.default_rng(s).permutation(len(first))], index=first.index)
            yp = yp.reindex(bid).to_numpy()
            a, b = split(d, yp, kind, s)
            sc2 = StandardScaler().fit(X[a])
            m = make("RF").fit(sc2.transform(X[a]), yp[a])
            aucs.append(float(roc_auc_score(yp[b], m.predict_proba(sc2.transform(X[b]))[:, 1])))
        v = float(np.mean(aucs))
        checks.append(C.check(f"{r}/RF", "L10b", v, "<= 0.60", "PASS" if v <= 0.60 else "FAIL",
                              f"labels permuted between builds before the split, seeds {C.SEEDS}, AUC: {aucs}"))
    else:
        checks.append(C.check(r, "L10b", None, "", "NA", "protocol runs it for M-A1 and M-B1 only"))
    checks.append(C.l11_missing(r, X[np.r_[tr, te]], {c: int(d[c].isna().sum()) for c in prep.cols}))
    if prep.text:
        checks.append(C.l12_unseen(r, d.astype({c: str for c in prep.text}),
                                   [c for c in prep.text if c in prep.cols], tr, te))
    checks.append(C.check(r, "L13", None, "", "NA", "single scoring of the test set applies to block R"))
    result["checks"] = checks
    result["env"] = C.env_info()
    result.update(timer.stamp())
    C.write_csv_gz(C.OUT / f"M_{rid}_pred.csv.gz", preds)
    C.write_json(out, result)
    C.log(f"M_{rid}: done in {result['seconds']} s")


def main():
    C.keep_awake()
    start = C.Timer()
    d = pd.read_csv(CSV, low_memory=False)
    if C.SMOKE:
        d = d[C.smoke_keep(d.tr_build_id)].reset_index(drop=True)
    for c in d.columns:                     # booleans are numbers, text columns are encoded
        if d[c].dtype == bool:
            d[c] = d[c].astype(int)
    y = C.smoke_labels(d.build_success.to_numpy().astype(int), d.tr_build_id)
    base = [c for c in PRE_BUILD if c in d.columns]
    type2 = [c for c in dict.fromkeys(TYPE2_TAXONOMY + TYPE2_SAME_SOURCE) if c in d.columns]
    type1 = [c for c in TYPE1 if c in d.columns]
    post = tuple(type1 + type2)
    C.log(f"pre-build columns {len(base)}, type-1 {len(type1)}, type-2 {len(type2)}")
    run(d, y, "A1-s42", cols=base, models=("RF", "LR", "GB"), l10b=True, posthoc=post)
    run(d, y, "A2-s42", cols=base, paper_rf=True, posthoc=post)
    run(d, y, "A3-s42", cols=base + type1, posthoc=post)
    run(d, y, "A4-s42", cols=base + type1 + [c for c in type2 if c not in type1], posthoc=post)
    run(d, y, "A5-s42", cols=base + [c for c in type1 + type2 if c not in ("tr_status", "quality_score")],
        posthoc=post)
    for s in C.SEEDS:
        run(d, y, f"B1-s{s}", cols=base, kind="build", seed=s, l10b=(s == 42), posthoc=post)
    run(d, y, "B2-s42", cols=base, kind="time", posthoc=post)
    run(d, y, "B3-s42", cols=base, kind="time_build", fit="train", posthoc=post)
    C.log(f"block M finished in {start.stamp()['seconds']} s")


if __name__ == "__main__":
    main()
