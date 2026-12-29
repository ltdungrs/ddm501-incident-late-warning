"""Population builders shared by the pre-flight and the experiment scripts (protocol sections B, C, D)."""
import numpy as np
import pandas as pd

from common import COUNT_COLS, CUT_JUNE, CUT_MAY, H72

FIG2 = ["assignment_group", "assigned_to", "subcategory", "opened_at", "closed_code", "location", "category",
        "u_symptom", "reassignment_count", "sys_mod_count"]                      # paper figure 2
TEXT17 = ["incident_state", "active", "reassignment_count", "reopen_count", "sys_mod_count", "contact_type",
          "location", "category", "subcategory", "impact", "urgency", "priority", "assignment_group", "knowledge",
          "u_priority_confirmation", "notify", "closed_code"]                    # paper page 103


def csv_order(d, cols):
    return [c for c in d.columns if c in set(cols)]


# ---------------------------------------------------------------- block F
def fatimah_population(d):
    f = d[d.resolved_at_dt.notna() & d.closed_at_dt.notna()].copy()
    f["row"] = f.index
    f = f.reset_index(drop=True)
    f["y_sla"] = (f.closed_at_dt <= f.resolved_at_dt).astype(int)
    f["y_72h"] = ((f.resolved_at_dt - f.opened_at_dt) > H72).astype(int)
    return f


def fatimah_incidents(f):
    g = f.groupby("number", sort=False)
    return pd.DataFrame({"opened": g.opened_at_dt.first(), "closed": g.closed_at_dt.first(),
                         "resolved": g.resolved_at_dt.first(), "y_sla": g.y_sla.first(), "y_72h": g.y_72h.first(),
                         "rows": g.size()})


# ---------------------------------------------------------------- block S
S_DROP = ["cmdb_ci", "problem_id", "rfc", "vendor", "caused_by", "number", "sys_mod_count", "incident_state",
          "active"]
S_TIME = ["sys_created_at", "opened_at", "sys_updated_at", "resolved_at", "closed_at"]
S_PARTS = ["year", "month", "day", "weekday", "hour"]
S_MODE = ["caller_id", "opened_by", "sys_created_by", "location", "category", "subcategory", "closed_code"]
S_UNKNOWN = ["u_symptom", "assignment_group", "assigned_to", "resolved_by"]


def sinkron_population(d, drop_zero=True):
    c = d[d.incident_state == "Closed"].drop_duplicates("number", keep="last").copy()
    c["row"] = c.index
    c["hours"] = (c.closed_at_dt - c.opened_at_dt).dt.total_seconds() / 3600
    if drop_zero:
        c = c[c.hours != 0]
    return c.reset_index(drop=True)


def sinkron_columns(d):
    """22 original columns in CSV order, then 25 time parts."""
    base = [c for c in d.columns if c not in S_DROP + S_TIME and c != "row" and c != "hours" and not c.endswith("_dt")]
    times = [c for c in d.columns if c in S_TIME]
    return base, [f"{t}__{p}" for t in times for p in S_PARTS]


def sinkron_frame(c, mode_rows=None):
    """Imputed feature frame. Mode is computed on mode_rows (None = all rows)."""
    base, parts = sinkron_columns(c)
    X = c[base].copy()
    fills = {}
    for col in S_MODE:
        src = X[col] if mode_rows is None else X[col].iloc[mode_rows]
        fills[col] = src[src != "?"].mode().iloc[0]
        X[col] = X[col].where(X[col] != "?", fills[col])
    for col in S_UNKNOWN:
        X[col] = X[col].where(X[col] != "?", "Unknown")
    t = {k: c[k + "_dt"] for k in S_TIME}
    t["sys_created_at"] = t["sys_created_at"].fillna(t["opened_at"])
    t["resolved_at"] = t["resolved_at"].fillna(t["closed_at"])
    for name in parts:
        col, p = name.split("__")
        s = t[col]
        X[name] = getattr(s.dt, {"weekday": "weekday"}.get(p, p)).astype(int)
    return X, fills


# ---------------------------------------------------------------- block R
CAT14 = ["priority", "impact", "urgency", "category", "subcategory", "location", "assignment_group", "u_symptom",
         "contact_type"]
NUM14 = ["reassignment_count", "sys_mod_count", "opened_hour", "opened_weekday", "group_load"]
F14 = CAT14 + NUM14
LOCATIONS = ["Location 204", "Location 161", "Location 143", "Location 108", "Location 93", "Location 51"]
OPEN_STATES_EXCLUDED = ["Resolved", "Closed"]


def group_load(events, query):
    """events: log sorted by sys_updated_at (stable). query: frame with index=number, columns t, assignment_group.
    For each ticket: number of OTHER incidents whose last row with sys_updated_at <= t has the same group and a state
    that is not Resolved/Closed. No group -> 0."""
    q = query.sort_values("t", kind="stable")
    ev_t = events.sys_updated_at_dt.to_numpy()
    ev_n = events.number.to_numpy()
    ev_g = events.assignment_group.to_numpy()
    ev_open = ~events.incident_state.isin(OPEN_STATES_EXCLUDED).to_numpy()
    current, count, out, i, n = {}, {}, {}, 0, len(events)
    for num, t, g in zip(q.index, q.t.to_numpy(), q.assignment_group.to_numpy()):
        while i < n and ev_t[i] <= t:
            old = current.get(ev_n[i])
            if old is not None:
                count[old] -= 1
            new = ev_g[i] if (ev_open[i] and ev_g[i] != "?") else None
            current[ev_n[i]] = new
            if new is not None:
                count[new] = count.get(new, 0) + 1
            i += 1
        if g == "?":
            out[num] = 0
        else:
            out[num] = count.get(g, 0) - (1 if current.get(num) == g else 0)
    return pd.Series(out)


def list_day(t):
    """Working day D whose list covers (19:00 of the previous working day, 19:00 of D]."""
    day = t.dt.normalize()
    day = day + pd.to_timedelta((t > day + pd.Timedelta(hours=19)).astype(int), unit="D")
    return day + pd.to_timedelta(day.dt.weekday.map({5: 2, 6: 1}).fillna(0).astype(int), unit="D")


def reference_table(d):
    """One row per eligible incident (priority 3-4 and not Resolved/Closed at t = opened + 4 h, has resolved_at)."""
    g = d.groupby("number", sort=False)
    opened = g.opened_at_dt.first()
    resolved = g.resolved_at_dt.last()
    events = d.sort_values("sys_updated_at_dt", kind="stable")
    t = events.number.map(opened) + pd.Timedelta(hours=4)
    asof = events[events.sys_updated_at_dt <= t].groupby("number", sort=False).tail(1).set_index("number")
    tab = asof[CAT14 + ["reassignment_count", "sys_mod_count", "incident_state", "sys_updated_at_dt"]].copy()
    tab["opened"] = opened.reindex(tab.index)
    tab["resolved"] = resolved.reindex(tab.index)
    tab["t"] = tab.opened + pd.Timedelta(hours=4)
    tab = tab[tab.priority.str[0].isin(["3", "4"]) & ~tab.incident_state.isin(OPEN_STATES_EXCLUDED)]
    tab = tab[tab.resolved.notna()].copy()
    tab["group_load"] = group_load(events, tab).reindex(tab.index).astype(int)
    tab["opened_hour"] = tab.opened.dt.hour
    tab["opened_weekday"] = tab.opened.dt.weekday
    for c in ("reassignment_count", "sys_mod_count"):
        tab[c] = tab[c].astype(int)
    tab["y"] = ((tab.resolved - tab.opened) > H72).astype(int)
    tab["duration_h"] = (tab.resolved - tab.opened).dt.total_seconds() / 3600
    tab["day"] = list_day(tab.t)
    tab["number"] = tab.index
    tab.index.name = None
    return tab.sort_values(["opened", "number"], kind="stable").reset_index(drop=True)


SPLITS_R = {"FIT": ("2016-03-01", "2016-04-14"), "VAL": ("2016-04-17", "2016-04-28"),
            "TEST": ("2016-05-01", "2016-06-01")}


def window(tab, lo, hi):
    return np.flatnonzero(((tab.opened >= pd.Timestamp(lo)) & (tab.opened < pd.Timestamp(hi))).to_numpy())


def may_list_rows(tab, test_idx):
    """TEST rows whose list day is in May (scored for Precision@50)."""
    d = tab.day.to_numpy()[test_idx]
    return test_idx[(d >= np.datetime64(CUT_MAY)) & (d < np.datetime64(CUT_JUNE))]


class UnknownEncoder:
    """Fitted on `fit`: missing, unseen and levels with < 20 rows become UNKNOWN."""

    def __init__(self, tab, fit, cats=CAT14, min_rows=20):
        self.keep = {}
        for c in cats:
            v = tab[c].iloc[fit]
            n = v[v != "?"].value_counts()
            self.keep[c] = sorted(n[n >= min_rows].index)
        self.cats = list(cats)

    def frame(self, tab, rows):
        """DataFrame with pandas categoricals (same categories for every split) and integer columns."""
        out = {}
        for c in self.cats:
            v = tab[c].iloc[rows]
            v = v.where(v.isin(self.keep[c]), "UNKNOWN")
            out[c] = pd.Categorical(v, categories=self.keep[c] + ["UNKNOWN"])
        for c in NUM14:
            out[c] = tab[c].iloc[rows].to_numpy().astype(np.int64)
        return pd.DataFrame(out)[F14]

    def codes(self, tab, rows):
        f = self.frame(tab, rows)
        for c in self.cats:
            f[c] = f[c].cat.codes.astype(np.int64)
        return f.to_numpy(dtype=np.float64)

    def params(self):
        return {c: list(map(str, v)) for c, v in self.keep.items()}
