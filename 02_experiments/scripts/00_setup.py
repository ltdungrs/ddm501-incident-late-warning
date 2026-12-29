"""Download the data, verify SHA256, record machine and versions, verify every count of protocol P5.

Exit code 1 on any mismatch. Archives are treated as data only: named members are extracted, no code in them runs.
"""
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import common as C
import numpy as np
import pandas as pd
import populations as P
from sklearn.model_selection import train_test_split

UCI_URL = "https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip"
CSV_SHA = "fd184bbfd62329cfe093e99da2ea7071905f2ead91900b448eb2635870821bef"
PKG_URL = "https://zenodo.org/api/records/17745286/files/lnm8910/build-prediction-ci-cd-app-1.0.4.zip/content"
PKG_SHA = "6540ae314dfc9afdd707f1ce73ffc6c2b31a5e470649dc2dfc11b753c2499977"
PKG_CSV = "data/travistorrent/travistorrent_100k_all_features.csv"


def download(url, path, expect=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        C.log(f"downloading {url}")
        part = path.with_suffix(".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "replication-script"})
            with urllib.request.urlopen(req, timeout=240) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
        except OSError as e:
            # Certificate verification stays on in both paths; curl uses its own trust store.
            C.log(f"urllib failed ({type(e).__name__}); retrying with curl")
            subprocess.run([shutil.which("curl"), "-sSfL", "-m", "240", "-o", str(part), url], check=True)
        part.rename(path)
    h = C.sha256(path)
    if expect and h != expect:
        sys.exit(f"SHA256 mismatch for {path.name}: {h} expected {expect}")
    return {"url": url, "file": path.relative_to(C.ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": h}


def main():
    timer = C.Timer()
    rows = []

    def expect(name, got, want):
        ok = got == want
        rows.append({"condition": name, "expected": want, "observed": got, "pass": bool(ok)})
        C.log(f"{'PASS' if ok else 'FAIL'}  {name}: observed {got}, expected {want}")

    # protocol file
    locked = (C.ROOT / "PROTOCOL_SHA256.txt").read_text(encoding="utf-8").split()[0]
    expect("protocol_lock.md sha256", C.sha256(C.ROOT / "protocol_lock.md"), locked)

    # data
    uci_zip = C.DATA / "uci498" / "uci498.zip"
    sources = [download(UCI_URL, uci_zip)]
    if not C.CSV_PATH.exists():
        with zipfile.ZipFile(uci_zip) as z, z.open("incident_event_log.csv") as src, open(C.CSV_PATH, "wb") as dst:
            shutil.copyfileobj(src, dst)
    csv_hash = C.sha256(C.CSV_PATH)
    sources.append({"url": UCI_URL + " (member incident_event_log.csv)", "sha256": csv_hash,
                    "file": C.CSV_PATH.relative_to(C.ROOT).as_posix(), "bytes": C.CSV_PATH.stat().st_size})
    expect("UCI 498 CSV sha256", csv_hash, CSV_SHA)

    d = C.load_log()
    expect("UCI 498 rows", len(d), 141712)
    expect("UCI 498 incidents", int(d.number.nunique()), 24918)
    expect("UCI 498 columns", len([c for c in d.columns if not c.endswith("_dt")]), 36)

    # block F
    f = P.fatimah_population(d)
    inc = P.fatimah_incidents(f)
    expect("F rows", len(f), 138571)
    expect("F positive rows", int(f.y_sla.sum()), 345)
    expect("F positive incidents", int(inc.y_sla.sum()), 57)
    _, te = train_test_split(np.arange(len(f)), test_size=0.2, stratify=f.y_sla, random_state=42)
    expect("F test rows (seed 42)", len(te), 27715)
    expect("F test positives (seed 42)", int(f.y_sla.to_numpy()[te].sum()), 69)
    tr = inc[(inc.opened < C.CUT_MAY) & (inc.closed < C.CUT_MAY)]
    ts = inc[(inc.opened >= C.CUT_MAY) & (inc.opened < C.CUT_JUNE)]
    expect("F time split train incidents / positives", [len(tr), int(tr.y_sla.sum())], [13087, 32])
    expect("F time split test incidents / positives", [len(ts), int(ts.y_sla.sum())], [7192, 18])

    # block S
    raw_closed = P.sinkron_population(d, drop_zero=False)
    expect("S made_sla before dropping zero durations",
           [int((raw_closed.made_sla == "true").sum()), int((raw_closed.made_sla == "false").sum())], [15803, 9115])
    s = P.sinkron_population(d)
    base, parts = P.sinkron_columns(s)
    expect("S rows", len(s), 24909)
    expect("S features (original + time parts)", [len(base), len(parts)], [22, 25])
    s_tr = s[(s.opened_at_dt < C.CUT_MAY) & (s.closed_at_dt < C.CUT_MAY)]
    s_te = s[(s.opened_at_dt >= C.CUT_MAY) & (s.opened_at_dt < C.CUT_JUNE)]
    expect("S time split train / test", [len(s_tr), len(s_te)], [14175, 7508])

    # block R
    tab = P.reference_table(d)
    idx = {k: P.window(tab, *v) for k, v in P.SPLITS_R.items()}
    expect("R FIT / VAL / TEST", [len(idx["FIT"]), len(idx["VAL"]), len(idx["TEST"])], [7997, 1038, 3232])
    may = tab.iloc[P.may_list_rows(tab, idx["TEST"])]
    per = may.groupby("day").y.agg(["size", "sum"])
    picks = int(np.minimum(per["size"], 50).sum())
    expect("R list days / tickets / late / picks", [len(per), len(may), int(may.y.sum()), picks], [22, 3190, 1753, 1078])
    top = may.sort_values(["priority", "opened", "number"], kind="stable").groupby("day").head(50)
    expect("R1 hits / picks", [int(top.y.sum()), len(top)], [591, 1078])
    loc = tab.location.iloc[idx["TEST"]].value_counts()
    expect("R locations with >=100 TEST tickets", sorted(loc[loc >= 100].index), sorted(P.LOCATIONS))

    # block M
    pkg = C.DATA / "mishra" / "package.zip"
    sources.append(download(PKG_URL, pkg, PKG_SHA))
    m_csv = C.DATA / "mishra" / "csv" / "travistorrent_100k_all_features.csv"
    with zipfile.ZipFile(pkg) as z:
        root = z.infolist()[0].filename
        if not m_csv.exists():
            m_csv.parent.mkdir(parents=True, exist_ok=True)
            with z.open(root + PKG_CSV) as src, open(m_csv, "wb") as dst:
                shutil.copyfileobj(src, dst)
    sources.append({"url": PKG_URL + f" (member {PKG_CSV})", "file": m_csv.relative_to(C.ROOT).as_posix(),
                    "bytes": m_csv.stat().st_size, "sha256": C.sha256(m_csv)})
    m = pd.read_csv(m_csv, low_memory=False)
    expect("M rows / columns / builds / projects",
           [len(m), m.shape[1], int(m.tr_build_id.nunique()), int(m.gh_project_name.nunique())],
           [100000, 77, 18095, 116])

    free_gb = shutil.disk_usage(C.ROOT).free / 1e9
    rows.append({"condition": "free space on the project drive >= 5 GB", "expected": ">= 5",
                 "observed": round(free_gb, 1), "pass": free_gb >= 5})
    expect("mains power", C.on_mains_power() is not False, True)     # unknown outside Windows

    env = C.env_info()
    env.update(timer.stamp())
    env["data_sources"] = sources
    env["protocol_sha256"] = locked
    C.write_json(C.RAW / "env.json", env)
    ok = all(r["pass"] for r in rows)
    C.write_json(C.RAW / "preflight.json", {"all_pass": ok, "conditions": rows, "env": C.env_info(), **timer.stamp()})
    C.log(f"pre-flight {'PASS' if ok else 'FAIL'} ({sum(r['pass'] for r in rows)}/{len(rows)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
