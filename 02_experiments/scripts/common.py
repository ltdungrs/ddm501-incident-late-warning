"""Shared code: paths, data loading, preprocessing helpers, metrics, cluster bootstrap, checks, run records.

Protocol: ../protocol_lock.md. Every script adds --smoke_test: 10% of incidents, permuted labels/targets (so no
real score exists), 1 seed, 2 Optuna trials, output under raw/smoke/, only run time printed.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "6")

import ctypes
import gzip
import hashlib
import io
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # 02_experiments
DATA = ROOT / "data"
RAW = ROOT / "raw"
DERIVED = ROOT.parent / "03_derived"
CSV_PATH = DATA / "uci498" / "incident_event_log.csv"
SMOKE = "--smoke_test" in sys.argv
OUT = RAW / "smoke" if SMOKE else RAW
N_JOBS = 6
SEEDS = [42] if SMOKE else [42, 7, 13, 21, 99]
N_BOOT = 1000
BOOT_SEED = 2026
DATE_FMT = "%d/%m/%Y %H:%M"
DATE_COLS = ["opened_at", "resolved_at", "closed_at", "sys_created_at", "sys_updated_at"]
COUNT_COLS = ["reassignment_count", "reopen_count", "sys_mod_count"]
CUT_MAY = pd.Timestamp("2016-05-01")
CUT_JUNE = pd.Timestamp("2016-06-01")
H72 = pd.Timedelta(hours=72)


def _short_warning(message, category, filename, lineno, line=None):
    return f"WARNING {Path(filename).name}:{lineno} {category.__name__}: {message}\n"


warnings.formatwarning = _short_warning


# ---------------------------------------------------------------- environment and run records
def cpu_name():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor()


def ram_gb():
    try:
        class M(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "abcdefg"]
        m = M()
        m.l = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.a / 2**30, 1)
    except Exception:
        return None


def on_mains_power():
    try:
        class P(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("pct", ctypes.c_byte),
                        ("r", ctypes.c_byte), ("t", ctypes.c_ulong), ("f", ctypes.c_ulong)]
        p = P()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
        return p.ac == 1
    except Exception:
        return None


def keep_awake():
    """Ask Windows not to sleep while this process runs (no system setting is changed)."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def env_info():
    pk = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "optuna",
          "matplotlib", "joblib", "threadpoolctl"]
    return {"hostname": os.environ.get("MACHINE_LABEL", "not recorded"), "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
            "ram_gb": ram_gb(), "os": f"{platform.system()} {platform.release()} {platform.version()}",
            "python": platform.python_version(), "n_jobs": N_JOBS,
            "libraries": {p: metadata.version(p) for p in pk}, "mains_power": on_mains_power(),
            "command": "python scripts/" + Path(sys.argv[0]).name + "".join(" " + a for a in sys.argv[1:])}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv_gz(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    frame.to_csv(buf, index=False, lineterminator="\n")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=6) as g:
        g.write(buf.getvalue().encode("utf-8"))
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data
def parse_dates(s):
    return pd.to_datetime(s.where(s != "?"), format=DATE_FMT)


def smoke_keep(numbers):
    """Deterministic 10% of incidents."""
    u = pd.unique(numbers)
    keep = set(np.random.default_rng(1).choice(u, size=len(u) // 10, replace=False))
    return numbers.isin(keep)


def load_log():
    """All columns as strings ('?' = missing) plus parsed dates in columns <name>_dt."""
    d = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    for c in DATE_COLS:
        d[c + "_dt"] = parse_dates(d[c])
    if SMOKE:
        d = d[smoke_keep(d.number)].reset_index(drop=True)
    return d


def smoke_labels(y, groups=None):
    """In smoke mode labels are permuted so that no real score is ever computed."""
    if not SMOKE:
        return y
    rng = np.random.default_rng(5)
    if groups is None:
        return y[rng.permutation(len(y))]
    codes, uniq = pd.factorize(groups)
    first = np.zeros(len(uniq), dtype=y.dtype)
    first[codes] = y
    return first[rng.permutation(len(uniq))][codes]


class Encoder:
    """Label encoding fitted on the rows `fit`; unseen value -> -1. Count columns are cast to int, not encoded."""

    def __init__(self, frame, cols, fit, counts=COUNT_COLS):
        self.cols = list(cols)
        self.counts = [c for c in cols if c in counts]
        self.classes = {c: np.sort(pd.unique(frame[c].to_numpy()[fit])) for c in cols if c not in self.counts}

    def transform(self, frame, rows=None):
        out = np.empty((len(frame) if rows is None else len(rows), len(self.cols)), dtype=np.float64)
        for j, c in enumerate(self.cols):
            v = frame[c].to_numpy() if rows is None else frame[c].to_numpy()[rows]
            if c in self.counts:
                out[:, j] = v.astype(np.int64)
            else:
                out[:, j] = pd.Categorical(v, categories=self.classes[c]).codes
        return out

    def params(self):
        return {c: list(map(str, v)) for c, v in self.classes.items()}


def scramble(frame, rows, cols, counts=COUNT_COLS):
    """Copy of frame where the given rows carry different values in cols (used by L7)."""
    f = frame[list(cols)].copy()
    for c in cols:
        v = f[c].to_numpy().copy()
        if c in counts:
            v[rows] = (v[rows].astype(np.int64) + 1000).astype(str)
        else:
            v[rows] = np.char.add(v[rows].astype(str), "#x").astype(object)
        f[c] = v
    return f


# ---------------------------------------------------------------- metrics
def safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def confusion(y, pred):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    return {"tp": int((y & pred).sum()), "fp": int((~y & pred).sum()),
            "fn": int((y & ~pred).sum()), "tn": int((~y & ~pred).sum())}


def class_scores(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": safe_div(tp + tn, tp + fp + fn + tn),
        "balanced_accuracy": 0.5 * (safe_div(tp, tp + fn) + safe_div(tn, tn + fp)),
        "mcc": float((tp * tn - fp * fn) / den) if den else 0.0,
        "class1": {"precision": safe_div(tp, tp + fp), "recall": safe_div(tp, tp + fn),
                   "f1": safe_div(2 * tp, 2 * tp + fp + fn)},
        "class0": {"precision": safe_div(tn, tn + fn), "recall": safe_div(tn, tn + fp),
                   "f1": safe_div(2 * tn, 2 * tn + fn + fp)},
    }


def predict_at(p, thr):
    """thr None = 0.5 with '>' (as estimator.predict); otherwise the validation threshold with '>='."""
    return (p > 0.5) if thr is None else (p >= thr)


def mcc_threshold(y, p):
    """Threshold among the observed scores with the highest MCC (ties: highest threshold)."""
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], np.asarray(y)[order].astype(np.float64)
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    last = np.r_[ps[1:] != ps[:-1], True]
    tp, fp, t = tp[last], fp[last], ps[last]
    fn, tn = P - tp, N - fp
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    m = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
    return float(t[int(np.argmax(m))])


def ece10(y, p):
    order = np.argsort(p, kind="stable")
    e = 0.0
    for idx in np.array_split(order, 10):
        if len(idx):
            e += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return float(e)


def calibration(y, p):
    from sklearn.linear_model import LogisticRegression
    q = np.clip(p, 1e-12, 1 - 1e-12)
    out = {"brier": float(np.mean((p - y) ** 2)), "ece": ece10(np.asarray(y, float), p),
           "slope": None, "intercept": None}
    if len(np.unique(y)) == 2 and np.ptp(q) > 0:
        lr = LogisticRegression(C=np.inf, max_iter=2000, tol=1e-8)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting penalty=None")
            lr.fit(np.log(q / (1 - q)).reshape(-1, 1), y)
        out["slope"], out["intercept"] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return out


def clf_metrics(y, p, thr=None, majority=None):
    """All test (or train) metrics for one set of probabilities of class 1."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pred = predict_at(p, thr).astype(int)
    c = confusion(y, pred)
    s = class_scores(c)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    minority = 1 if n1 <= n0 else 0
    major = majority if majority is not None else 1 - minority
    two = n1 > 0 and n0 > 0
    out = {"n": len(y), "n_class1": n1, "n_class0": n0, "minority_class": minority,
           "threshold": thr if thr is not None else 0.5, "threshold_rule": "p > 0.5" if thr is None else "p >= t",
           "confusion": c, "majority_class": major,
           "majority_baseline_accuracy": safe_div(n1 if major == 1 else n0, len(y)), **s,
           "minority": s[f"class{minority}"],
           "auc_hard": float(roc_auc_score(y, pred)) if two else None,
           "auc_prob": float(roc_auc_score(y, p)) if two else None,
           "pr_auc_class1": float(average_precision_score(y, p)) if two else None,
           "pr_auc_minority": float(average_precision_score(y == minority, p if minority else 1 - p)) if two else None,
           "prevalence_minority": safe_div(min(n1, n0), len(y)), "prevalence_class1": safe_div(n1, len(y))}
    return out


# ---------------------------------------------------------------- cluster bootstrap (weights on sorted arrays)
def boot_weights(n_clusters, seed=BOOT_SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, n_clusters), dtype=np.int32)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
    return W


def cluster_sums(codes, values, n):
    return np.stack([np.bincount(codes, weights=v, minlength=n) for v in values], axis=1)


def boot_confusion(W, codes, y, pred):
    y = y.astype(float)
    pred = pred.astype(float)
    C = cluster_sums(codes, [y * pred, (1 - y) * pred, y * (1 - pred), (1 - y) * (1 - pred)], W.shape[1])
    tp, fp, fn, tn = (W.astype(np.float64) @ C).T
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = tp / (tp + fn)
        spec = tn / (tn + fp)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"accuracy": (tp + tn) / (tp + fp + fn + tn),
                "precision1": np.where(tp + fp > 0, tp / (tp + fp), 0.0), "recall1": rec,
                "f1_1": np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0),
                "precision0": np.where(tn + fn > 0, tn / (tn + fn), 0.0), "recall0": spec,
                "f1_0": np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0),
                "auc_hard": 0.5 * (rec + spec), "mcc": np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)}


def boot_auc_ap(W, codes, y, p, chunk=50):
    """Weighted ROC AUC and average precision for every bootstrap replicate (ties grouped)."""
    order = np.argsort(p, kind="stable")
    ps, ys, cs = p[order], y[order].astype(np.float64), codes[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    auc = np.empty(len(W))
    ap = np.empty(len(W))
    for a in range(0, len(W), chunk):
        w = W[a:a + chunk][:, cs].astype(np.float64)
        pos = np.add.reduceat(w * ys, starts, axis=1)
        neg = np.add.reduceat(w * (1 - ys), starts, axis=1)
        P, N = pos.sum(1), neg.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            below = np.cumsum(neg, axis=1) - neg
            auc[a:a + chunk] = (pos * (below + 0.5 * neg)).sum(1) / (P * N)
            rp, rn = pos[:, ::-1], neg[:, ::-1]
            tp = np.cumsum(rp, axis=1)
            tot = tp + np.cumsum(rn, axis=1)
            prec = np.where(tot > 0, tp / np.where(tot > 0, tot, 1), 0.0)
            ap[a:a + chunk] = (rp * prec).sum(1) / P
    return auc, ap


def ci(x):
    x = np.asarray(x, float)
    ok = x[np.isfinite(x)]
    if not len(ok):
        return [None, None]
    return [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))]


# ---------------------------------------------------------------- checks L1-L14
def check(run_id, cid, value, threshold, status, detail=""):
    return {"run_id": run_id, "check_id": cid, "value": value, "threshold": threshold, "status": status,
            "detail": detail}


def row_keys(frame):
    return pd.util.hash_pandas_object(frame.astype(str), index=False).to_numpy()


def l1_same_incident(run_id, inc, train_like, test):
    n = len(np.intersect1d(np.unique(inc[train_like]), np.unique(inc[test])))
    return check(run_id, "L1", n, "0", "PASS" if n == 0 else "FAIL", "incidents present on both sides")


def l2_exact_duplicates(run_id, X, y, train, test):
    """X: DataFrame of the raw values of the features used by the run."""
    k = row_keys(X)
    share = float(np.isin(k[test], k[train]).mean())
    kl = row_keys(X.assign(_y=y))
    share_l = float(np.isin(kl[test], kl[train]).mean())
    return check(run_id, "L2", share, "<= 0.01", "PASS" if share <= 0.01 else "FAIL",
                 f"share of test rows identical to a train row on all features; identical including label: {share_l:.6f}")


def l3_near_duplicates(run_id, X, inc, train, test, drop):
    cols = [c for c in X.columns if c not in drop]
    k = row_keys(X[cols])
    share = float(np.isin(k[test], k[train]).mean())
    pair = row_keys(pd.DataFrame({"k": k, "i": inc}))
    same = int(np.isin(pair[test], pair[train]).sum())
    status = "FAIL" if same else ("WARN" if share > 0 else "PASS")
    return check(run_id, "L3", share, "no same-incident pair", status,
                 f"after dropping count/time columns {sorted(set(drop) & set(X.columns))}: test rows with a same-incident "
                 f"near twin in train: {same}; share of test rows with any near twin: {share:.6f}")


def l4_label_time(run_id, known_train, pred_test):
    a, b = known_train.max(), pred_test.min()
    viol = int((pred_test < a).sum())
    gap = float((a - b) / np.timedelta64(1, "h"))
    return check(run_id, "L4", gap, "<= 0 h", "PASS" if a <= b else "FAIL",
                 f"latest label-known time of train {pd.Timestamp(a)}; earliest prediction time of test {pd.Timestamp(b)}; "
                 f"test rows earlier than the former: {viol}")


def l5_known_answer(run_id, n_known, n_test):
    return check(run_id, "L5", int(n_known), "0", "PASS" if n_known == 0 else "FAIL",
                 f"test rows whose answer is already known at the row time, of {n_test}")


def l6_posthoc(run_id, used):
    return check(run_id, "L6", len(used), "0", "PASS" if not used else "FAIL",
                 "features only available after prediction time: " + (", ".join(used) if used else "none"))


def l8_resampling(run_id, resampled, y_eval_before, y_eval_after):
    if not resampled:
        return check(run_id, "L8", None, "", "NA", "no resampling in this run")
    same = all(np.array_equal(a, b) for a, b in zip(y_eval_before, y_eval_after))
    return check(run_id, "L8", int(same), "1", "PASS" if same else "FAIL",
                 "validation/test labels and size unchanged; resampling applied to train only")


def l9_single_feature(run_id, X_train, y_train, X_eval, y_eval, names, where):
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    res = {}
    for j, c in enumerate(names):
        t = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train[:, [j]], y_train)
        pr = t.predict_proba(X_eval[:, [j]])
        res[c] = float(roc_auc_score(y_eval, pr[:, 1]))
    worst = max(res, key=res.get)
    v = res[worst]
    status = "FAIL" if v > 0.90 else ("WARN" if v >= 0.80 else "PASS")
    return check(run_id, "L9", v, "<= 0.90 (WARN from 0.80)", status,
                 f"max single-feature AUC on {where}: {worst}; all: " +
                 "; ".join(f"{k}={x:.4f}" for k, x in sorted(res.items(), key=lambda z: -z[1])))


def l11_missing(run_id, X, raw_missing):
    n = int(np.isnan(np.asarray(X, float)).sum())
    return check(run_id, "L11", n, "0", "PASS" if n == 0 else "FAIL",
                 "missing values / '?' left after preprocessing; missing per column before preprocessing: " +
                 ("; ".join(f"{k}={v}" for k, v in raw_missing.items() if v) or "none"))


def l12_unseen(run_id, frame, cat_cols, train, test):
    res = {}
    for c in cat_cols:
        v = frame[c].to_numpy()
        res[c] = float((~pd.Series(v[test]).isin(pd.unique(v[train]))).mean())
    worst = max(res, key=res.get) if res else None
    val = res[worst] if worst else 0.0
    return check(run_id, "L12", val, "<= 0.05 per column", "PASS" if val <= 0.05 else "WARN",
                 "share of test rows with a category unseen in train: " +
                 "; ".join(f"{k}={x:.4f}" for k, x in res.items()))


def l14_gap(run_id, train_pr, test_pr):
    if train_pr is None or test_pr is None:
        return check(run_id, "L14", None, "<= 0.10", "NA", "PR-AUC not defined")
    g = train_pr - test_pr
    return check(run_id, "L14", g, "<= 0.10", "PASS" if g <= 0.10 else "WARN", "train minus test PR-AUC (minority class)")


class Timer:
    def __init__(self):
        self.t = time.time()
        self.start = now()

    def stamp(self):
        return {"start_utc": self.start, "end_utc": now(), "seconds": round(time.time() - self.t, 2)}
