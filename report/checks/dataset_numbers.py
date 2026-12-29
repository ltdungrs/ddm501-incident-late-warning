"""Count every dataset number quoted in the report. Counting only: no model is trained.

Data: UCI 498 "Incident management process enriched event log", CC BY 4.0, doi:10.24432/C57S4H
  https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip
  CSV sha256 fd184bbfd62329cfe093e99da2ea7071905f2ead91900b448eb2635870821bef
Usage: python dataset_numbers.py path/to/incident_event_log.csv > dataset_numbers_stdout.txt
"""
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta

EXPECTED_SHA = "fd184bbfd62329cfe093e99da2ea7071905f2ead91900b448eb2635870821bef"
T0_H, LATE_H, K = 4, 72, 50


def ts(s):
    return datetime.strptime(s, "%d/%m/%Y %H:%M") if s != "?" else None


def pct(a, b):
    return f"{100 * a / b:.1f}% ({a}/{b})"


def median(xs):
    w = sorted(xs)
    n = len(w)
    return w[n // 2] if n % 2 else (w[n // 2 - 1] + w[n // 2]) / 2


path = sys.argv[1]
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert sha == EXPECTED_SHA, sha
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print("sha256", sha)
print("csv_bytes", os.path.getsize(path), "events", len(rows), "bytes_per_event", round(os.path.getsize(path) / len(rows), 1))
print("exact duplicate rows", len(rows) - len({tuple(r.values()) for r in rows}))

cases = defaultdict(list)
for r in rows:
    cases[r["number"]].append(r)
for v in cases.values():
    v.sort(key=lambda r: (ts(r["sys_updated_at"]), int(r["sys_mod_count"])))
print("incidents", len(cases))

# events per hour over the whole log
per_hour = Counter(ts(r["sys_updated_at"]).strftime("%Y-%m-%d %H") for r in rows)
print("events per active hour: p50", median(per_hour.values()), "max", max(per_hour.values()))

scope = [v for v in cases.values()
         if v[-1]["priority"][0] in "34" and datetime(2016, 3, 1) <= ts(v[0]["opened_at"]) < datetime(2016, 6, 1)]
lab = [v for v in scope if ts(v[-1]["resolved_at"])]
print("\n== SCOPE: priority 3-4, opened 2016-03-01..05-31")
print("incidents", len(scope), "with resolved_at", len(lab), "without", pct(len(scope) - len(lab), len(scope)))
ev_scope = sum(len(v) for v in scope)
print("events in scope", ev_scope, "per incident mean", round(ev_scope / len(scope), 2), "median", median([len(v) for v in scope]))
print("events per month in scope (mean of 3)", round(ev_scope / 3))
print("incidents per month in scope (mean of 3)", round(len(scope) / 3))


def hours(v):
    return (ts(v[-1]["resolved_at"]) - ts(v[0]["opened_at"])).total_seconds() / 3600


def late(v):
    return hours(v) > LATE_H


def month(v):
    return ts(v[0]["opened_at"]).month


print("resolved_at < opened_at", sum(hours(v) < 0 for v in lab))
print("late >72h all", pct(sum(map(late, lab)), len(lab)))
for m in (3, 4, 5):
    s = [v for v in lab if month(v) == m]
    print("  month", m, "late", pct(sum(map(late, s)), len(s)))
for p in "34":
    s = [v for v in lab if v[-1]["priority"][0] == p]
    print("  priority", p, "late", pct(sum(map(late, s)), len(s)))

print("\n== future values already present on the FIRST event (scope)")
for c in ("closed_at", "resolved_at", "closed_code", "resolved_by"):
    print(" ", c, pct(sum(v[0][c] != "?" for v in scope), len(scope)))

print("\n== prediction time choices (scope with label)")
for h in (0, 1, 4, 24):
    o = [v for v in lab if hours(v) > h]
    o2 = [v for v in o if month(v) in (4, 5)]
    base2 = [v for v in lab if month(v) in (4, 5)]
    print(f"h={h}: open share {pct(len(o), len(lab))}; late among open {pct(sum(map(late, o)), len(o))};"
          f" Apr-May open {pct(len(o2), len(base2))} late among open {pct(sum(map(late, o2)), len(o2))};"
          f" hours left to the 72h mark {LATE_H - h}")


def t0(v):
    return ts(v[0]["opened_at"]) + timedelta(hours=T0_H)


def snapshot(v):
    """Last event known at prediction time t0; point-in-time correct."""
    seen = [r for r in v if ts(r["sys_updated_at"]) <= t0(v)]
    return seen[-1] if seen else None


# population at t: opened Mar-May, priority 3-4 AT t, state at t not Resolved/Closed, has resolved_at
snaps = {n: snapshot(v) for n, v in cases.items()
         if datetime(2016, 3, 1) <= ts(v[0]["opened_at"]) < datetime(2016, 6, 1)}
cand = [v for n, v in cases.items() if snaps.get(n) is not None and snaps[n]["priority"][0] in "34"
        and snaps[n]["incident_state"] not in ("Resolved", "Closed") and ts(v[-1]["resolved_at"])]
S = lambda v: snaps[v[0]["number"]]
print("\n== population at +4h (values known at t):", len(cand), "late", pct(sum(map(late, cand)), len(cand)), "per month", round(len(cand) / 3))

print("\n== daily workload, weekdays of April-May (day = day of t0 for candidates, opening day otherwise)")
AM = lambda d: d.month in (4, 5) and d.year == 2016 and d.weekday() < 5


def list_day(v):
    t = t0(v)
    d = t.replace(hour=0, minute=0, second=0)
    if t > d + timedelta(hours=19):
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def per_day(items, key):
    c = defaultdict(list)
    for v in items:
        d = key(v).date()
        if AM(d):
            c[d].append(v)
    return c


opened = per_day(lab, lambda v: ts(v[0]["opened_at"]))
opened_all = per_day(scope, lambda v: ts(v[0]["opened_at"]))
cd = per_day([v for v in cand if month(v) in (4, 5)], list_day)
print("weekdays", len(cd))
for name, vals in (("opened (all in scope)", [len(x) for x in opened_all.values()]),
                   ("opened (labelled)", [len(x) for x in opened.values()]),
                   ("late opened that day", [sum(map(late, x)) for x in opened.values()]),
                   ("candidates at t0", [len(x) for x in cd.values()]),
                   ("late candidates at t0", [sum(map(late, x)) for x in cd.values()])):
    print(f"  {name}: median {median(vals)} mean {sum(vals) / len(vals):.1f} max {max(vals)}")

L = [sum(map(late, x)) for x in cd.values()]
ceil = [min(K, l) / l for l in L if l]
print(f"recall@{K} ceiling: median-day {100 * min(K, median(L)) / median(L):.1f}% mean-of-days {100 * sum(ceil) / len(ceil):.1f}%")
may = per_day([v for v in cand if month(v) == 5], list_day)


def evaluate(days, order):
    hit = shown = 0
    prec, rec = [], []
    for x in days.values():
        top = sorted(x, key=order)[:K]
        h = sum(map(late, top))
        l = sum(map(late, x))
        hit += h
        shown += len(top)
        prec.append(h / len(top))
        if l:
            rec.append(h / l)
    return (f"precision pooled {pct(hit, shown)} mean-of-days {100 * sum(prec) / len(prec):.1f}%;"
            f" recall mean-of-days {100 * sum(rec) / len(rec):.1f}%; days {len(days)}")


for name, days in (("Apr-May", cd), ("May", may)):
    n = sum(len(x) for x in days.values())
    l = sum(sum(map(late, x)) for x in days.values())
    picks = sum(min(K, len(x)) for x in days.values())
    exp = sum(min(K, len(x)) * sum(map(late, x)) / len(x) for x in days.values())
    print(f"{name}: tickets {n}, late {pct(l, n)}; picks {picks}; random {K} a day {100 * exp / picks:.1f}%")
    order = lambda v: (S(v)["priority"][0], ts(v[0]["opened_at"]), v[0]["number"])
    print(f"{name} fixed order 'priority, then opened first' on new tickets @{K}: " + evaluate(days, order))
    hits = sum(sum(map(late, sorted(x, key=order)[:K])) for x in days.values())
    print(f"{name} its pooled recall {pct(hits, l)}")
    Lm = [sum(map(late, x)) for x in days.values()]
    cm = [min(K, a) / a for a in Lm if a]
    print(f"{name} recall@{K} ceiling mean-of-days {100 * sum(cm) / len(cm):.1f}%, pooled {pct(sum(min(K, a) for a in Lm), l)}, median late per day {median(Lm)}")
    sizes = [len(x) for x in days.values()]
    print(f"{name} tickets per list: median {median(sizes)} max {max(sizes)}")

print("\n== calendar (scope): when incidents are opened")
op = [ts(v[0]["opened_at"]) for v in scope]
print("Mon-Fri", pct(sum(d.weekday() < 5 for d in op), len(op)))
print("Mon-Fri 07:00-18:59", pct(sum(d.weekday() < 5 and 7 <= d.hour < 19 for d in op), len(op)))
t0h = Counter(t0(v).strftime("%Y-%m-%d %H") for v in cand)
print("candidates reaching t0 per active hour: p50", median(t0h.values()), "max", max(t0h.values()))

print("\n== signal known at t0 (April-May candidates)")
am = [v for v in cand if month(v) in (4, 5)]
for label, f in (("reassignment 0", lambda n: n == 0), ("reassignment 1", lambda n: n == 1), ("reassignment >=2", lambda n: n >= 2)):
    s = [v for v in am if f(int(S(v)["reassignment_count"]))]
    print(" ", label, "late", pct(sum(map(late, s)), len(s)))
for field in ("assignment_group", "subcategory", "location"):
    g = defaultdict(list)
    for v in am:
        g[S(v)[field]].append(late(v))
    big = sorted((sum(x) / len(x), k, len(x)) for k, x in g.items() if len(x) >= 100 and k != "?")
    print(f"  {field}: values with >=100 cases {len(big)}; late share min {100 * big[0][0]:.1f}% median {100 * median([b[0] for b in big]):.1f}%"
          f" max {100 * big[-1][0]:.1f}%; cases covered {sum(b[2] for b in big)}/{len(am)}")
top = [k for k, _ in Counter(S(v)["location"] for v in am if S(v)["location"] != "?").most_common(10)]
rates = []
for k in top:
    s = [v for v in am if S(v)["location"] == k]
    rates.append(sum(map(late, s)) / len(s))
print(f"  10 busiest locations: late share {100 * min(rates):.1f}% .. {100 * max(rates):.1f}%")

print("\n== lookup-table rule on (group, subcategory) at t0: how sparse is it")
train = [v for v in cand if month(v) in (3, 4)]
test = [v for v in cand if month(v) == 5]
key = lambda v: (S(v)["assignment_group"], S(v)["subcategory"])
cnt = Counter(map(key, train))
print("distinct combinations Mar-Apr", len(cnt), "with <20 cases", pct(sum(c < 20 for c in cnt.values()), len(cnt)))
print("May candidates whose combination has <20 cases in Mar-Apr", pct(sum(cnt[key(v)] < 20 for v in test), len(test)))
print("May candidates whose combination never seen in Mar-Apr", pct(sum(cnt[key(v)] == 0 for v in test), len(test)))
gtr = {S(v)["assignment_group"] for v in train}
print("May candidates whose group unseen in Mar-Apr", pct(sum(S(v)["assignment_group"] not in gtr for v in test), len(test)))
print("distinct at t0, all candidates: groups", len({S(v)["assignment_group"] for v in cand} - {"?"}),
      "subcategories", len({S(v)["subcategory"] for v in cand} - {"?"}),
      "locations", len({S(v)["location"] for v in cand} - {"?"}))

print("\n== missing values in the t0 snapshot (candidates)")
for c in ("assignment_group", "assigned_to", "category", "subcategory", "location", "u_symptom", "cmdb_ci", "contact_type"):
    print(" ", c, pct(sum(S(v)[c] == "?" for v in cand), len(cand)))
for m in (3, 4, 5):
    s = [v for v in cand if month(v) == m]
    print("  assignment_group missing, month", m, pct(sum(S(v)["assignment_group"] == "?" for v in s), len(s)))

print("\n== people in scope")
print("caller_id", len({v[0]["caller_id"] for v in scope}),
      "assigned_to", len({r["assigned_to"] for v in scope for r in v} - {"?"}),
      "assignment_group", len({r["assignment_group"] for v in scope for r in v} - {"?"}),
      "location", len({v[0]["location"] for v in scope} - {"?"}))
print("reopened at least once", pct(sum(int(v[-1]["reopen_count"]) > 0 for v in scope), len(scope)))

print("\n== extra")
print("reassigned at least once (scope)", pct(sum(int(v[-1]["reassignment_count"]) > 0 for v in scope), len(scope)))
print("priority of last event, all incidents:", dict(sorted(Counter(v[-1]["priority"] for v in cases.values()).items())))
print("contact_type Phone, all events", pct(sum(r["contact_type"] == "Phone" for r in rows), len(rows)))


def best_cut(items, end):
    """Best single threshold on (end - opened_at) that reproduces made_sla == false."""
    xs = sorted(((ts(v[-1][end]) - ts(v[0]["opened_at"])).total_seconds() / 86400, v[-1]["made_sla"] == "false") for v in items)
    ahead = sum(m for _, m in xs)            # cut below every value: all predicted missed
    best, cut, ok_below = ahead, 0.0, 0
    for i, (d, miss) in enumerate(xs):
        ok_below += not miss
        ahead -= miss
        if (i + 1 == len(xs) or xs[i + 1][0] != d) and ok_below + ahead > best:
            best, cut = ok_below + ahead, d
    return cut, 100 * best / len(xs), len(xs)


p3 = [v for v in cases.values() if v[-1]["priority"][0] == "3"]
for end in ("closed_at", "resolved_at"):
    cut, agree, n = best_cut([v for v in p3 if ts(v[-1][end])], end)
    print(f"made_sla (P3) reproduced by cut on opened->{end}: {cut:.2f} days, agreement {agree:.1f}% (n={n})")
gap = [(ts(v[-1]["closed_at"]) - ts(v[-1]["resolved_at"])).total_seconds() / 86400 for v in cases.values() if ts(v[-1]["resolved_at"]) and ts(v[-1]["closed_at"])]
print("resolved->closed days median", round(median(gap), 2))

# class balance of the training population (tickets still open at t0), per opening month
print("\n== late share among candidates at t0, per opening month")
for m in (3, 4, 5):
    s = [v for v in cand if month(v) == m]
    print("  month", m, "late among candidates", pct(sum(map(late, s)), len(s)))

# ---- business metric BG1: one definition for baseline, live labels and A/B ----
# late = not resolved 72h after opening; denominator = every P3-4 ticket opened in the period.
# A ticket without resolved_at ends at its first Resolved/Closed event.
def ended_late(v):
    if ts(v[-1]["resolved_at"]):
        return late(v)
    fr = [ts(r["sys_updated_at"]) for r in v if r["incident_state"] in ("Resolved", "Closed")]
    return bool(fr) and (min(fr) - ts(v[0]["opened_at"])).total_seconds() / 3600 > LATE_H


print("\n== BG1: all P3-4 opened in the period")
for label, ms in (("Mar-May", (3, 4, 5)), ("month 3", (3,)), ("month 4", (4,)), ("month 5", (5,))):
    x = [v for v in scope if month(v) in ms]
    print(f"  {label}: late {pct(sum(map(ended_late, x)), len(x))}")
nores = [v for v in scope if not ts(v[-1]["resolved_at"])]
print("  without resolved_at", len(nores), "| first event already Resolved",
      sum(v[0]["incident_state"] == "Resolved" for v in nores), "| late among them", sum(map(ended_late, nores)))

# ---- the current order on the real queue, carried-over tickets included ----
print("\n== open queue at 13:00 on May weekdays (age 4h-72h, values known then)")
hit = shown = short = 0
exp = qn = ql = 0.0
pool = [v for v in cases.values() if datetime(2016, 4, 25) <= ts(v[0]["opened_at"]) < datetime(2016, 6, 1)
        and ts(v[-1]["resolved_at"])]
d = datetime(2016, 5, 2, 13)
while d < datetime(2016, 6, 1):
    if d.weekday() < 5:
        q = []
        for v in pool:
            o = ts(v[0]["opened_at"])
            age = (d - o).total_seconds() / 3600
            if 4 <= age < 72 and ts(v[-1]["resolved_at"]) > d:
                now = [r for r in v if ts(r["sys_updated_at"]) <= d]
                if now and now[-1]["priority"][0] in "34":
                    q.append((now[-1]["priority"][0], o, v[0]["number"], late(v), 72 - age))
        top = sorted(q)[:K]
        hit += sum(x[3] for x in top)
        shown += len(top)
        short += sum(x[4] < 24 for x in top)
        exp += len(top) * sum(x[3] for x in q) / len(q)
    d += timedelta(days=1)
print(f"  current order top-{K}: late {pct(hit, shown)}; random {K} from the same queue {100 * exp / shown:.1f}%;"
      f" picks with under 24h left {pct(short, shown)}")

# ---- load, working hours and true bursts ----
print("\n== load (all events in the log, Mar-May 2016)")
allrows = [ts(r["sys_updated_at"]) for r in rows if r["sys_updated_at"] != "?"]
in_q = [t for t in allrows if datetime(2016, 3, 1) <= t < datetime(2016, 6, 1)]
per_h = Counter(t.strftime("%Y-%m-%d %H") for t in in_q)
whours, d = [], datetime(2016, 3, 1)
while d < datetime(2016, 6, 1):
    if d.weekday() < 5:
        whours += [per_h.get((d + timedelta(hours=h)).strftime("%Y-%m-%d %H"), 0) for h in range(7, 19)]
    d += timedelta(days=1)
print("  working hours (Mon-Fri 07:00-18:59):", len(whours), "events per hour median", median(whours),
      "mean", round(sum(whours) / len(whours)))
per_min = Counter(t.strftime("%Y-%m-%d %H:%M") for t in in_q)
top = per_min.most_common(1)[0]
print("  busiest minute", top[0], "events", top[1], "=", round(top[1] / 60, 1), "per second; margin at 10/s", round(10 / (top[1] / 60), 1))
five = Counter((t0(v).replace(second=0) - timedelta(minutes=t0(v).minute % 5)) for v in cand)
print("  busiest 5-minute scoring batch (tickets reaching t0):", max(five.values()))

# ---- daily-volume data-quality rule ----
print("\n== daily volume rule, April-May: tickets opened per day, deviation > 50% from the median of 4 weeks")
opened_day = Counter(ts(v[0]["opened_at"]).date() for v in scope)
start, end = datetime(2016, 4, 1).date(), datetime(2016, 5, 31).date()
days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
old = [d for d in days if abs(opened_day.get(d, 0) - median([opened_day.get(d - timedelta(days=i), 0) for i in range(1, 29)])) > 0.5 * median([opened_day.get(d - timedelta(days=i), 0) for i in range(1, 29)])]
print(f"  old rule (median of previous 28 calendar days): fires {len(old)}/{len(days)} days, {sum(d.weekday() >= 5 for d in old)} of them weekend days")
wk = [d for d in days if d.weekday() < 5]
new = []
for d in wk:
    ref = median([opened_day.get(d - timedelta(weeks=i), 0) for i in range(1, 5)])
    if abs(opened_day.get(d, 0) - ref) > 0.5 * ref:
        new.append(d)
print(f"  new rule (weekdays only, same weekday of previous 4 weeks): fires {len(new)}/{len(wk)} weekdays:", ", ".join(f"{d} ({opened_day.get(d, 0)})" for d in new))

# ---- distinct values without the missing marker ----
print("\n== distinct values without '?' (scope)")
print("  caller_id", len({v[0]["caller_id"] for v in scope} - {"?"}),
      "| assignment_group", len({r["assignment_group"] for v in scope for r in v} - {"?"}),
      "| assigned_to", len({r["assigned_to"] for v in scope for r in v} - {"?"}),
      "| location (first event)", len({v[0]["location"] for v in scope} - {"?"}))

# how often would the "no ingest event for 30 minutes" switch fire in working hours
print("\n== quiet ingest: share of working minutes (Mar-May) with no event in the previous 30 minutes")
minute_set = set(t.replace(second=0) for t in allrows)
quiet = total = 0
d = datetime(2016, 3, 1)
while d < datetime(2016, 6, 1):
    if d.weekday() < 5:
        for k in range(12 * 60):
            now = d + timedelta(hours=7, minutes=k)
            total += 1
            quiet += not any(now - timedelta(minutes=j) in minute_set for j in range(30))
    d += timedelta(days=1)
print("  ", pct(quiet, total))
