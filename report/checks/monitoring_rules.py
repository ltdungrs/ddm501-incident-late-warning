"""Simulation of the report's monitoring, roll-back and promotion rules on the saved May 2016 predictions.
No model is trained. The SQL rate table is a group-by (late share per group and sub-category) and is rebuilt
from the event log for other windows; the rebuild of the report's own window is checked against p_R2.
Limits: one month of data; samples are drawn with replacement from May tickets; a "better" model is synthetic
(LightGBM's calibrated score plus a share of the true outcome), its calibration is taken as that of May.
Usage: python -I monitoring_rules.py R_test_pred.csv.gz incident_event_log.csv res_tab_sim.tex
"""
import sys
import numpy as np
import pandas as pd

rng = np.random.default_rng(2016)
R = {}                                          # values that go into the report table
SHARE, BASE_LIFT, RETURN_LIFT, MARGIN = 0.31, 5.0, 10.0, 3.0
MONTH = 4305                                   # tickets reaching the 4-hour mark per month (report, DR-04)

d = pd.read_csv(sys.argv[1], dtype={"number": str})
d = d.sort_values(["opened", "number"], kind="stable").reset_index(drop=True)   # tie-break of equal scores
y = d.y.to_numpy(float)
rule, lr, gbm = d.p_R2.to_numpy(), d.pc_R3_none.to_numpy(), d.pc_R4_none.to_numpy()
loc = pd.factorize(d.location)[0]
N = len(d)


def top(score, idx):
    k = int(round(SHARE * len(idx)))
    return np.lexsort((idx, -score[idx]))[:k]


def p31(score, idx):
    return 100 * y[idx][top(score, idx)].mean()


def lift(score, idx):
    return p31(score, idx) - 100 * y[idx].mean()


def draw(n):
    return rng.integers(0, N, n)


def ece(idx, prob, bins=10):
    o = np.argsort(prob[idx], kind="stable")
    yy, pp = y[idx][o], prob[idx][o]
    return sum(len(i) * abs(yy[i].mean() - pp[i].mean()) for i in np.array_split(np.arange(len(idx)), bins)) / len(idx)


def shuffled(score, share):
    s = score.copy()
    i = rng.choice(N, int(share * N), replace=False)
    s[i] = s[rng.permutation(i)]
    return s


def better(lead):
    """LightGBM score with a share of the true outcome added, so that its P@31% on all of May beats the rule by `lead`."""
    all_ = np.arange(N)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if p31(gbm + mid * y, all_) - p31(rule, all_) < lead:
            lo = mid
        else:
            hi = mid
    return gbm + hi * y


print(f"May test: {N} tickets, late {100 * y.mean():.1f}%")
for name, s in (("SQL rule", rule), ("Logistic", lr), ("LightGBM", gbm)):
    print(f"  {name}: P@31% {p31(s, np.arange(N)):.1f}%, lift over base rate {lift(s, np.arange(N)):+.1f}, "
          f"mean score {100 * s.mean():.1f}%, ECE {ece(np.arange(N), s):.3f}")

# ---------------------------------------------------------------- A. fall-back while the rule (or the model) is live
print("\nA. Fall back one step when P@31% minus base rate < 5 points (control tickets); B = 4000")
cases = [("SQL rule as in May", rule), ("LightGBM as in May", gbm), ("half of the scores shuffled", shuffled(rule, .5)),
         ("ranking broken (all scores shuffled)", shuffled(rule, 1.0))]
for c in (.1, .2):
    for total in (N, MONTH):
        n4 = int(round(c * total))
        print(f"  control {int(100 * c)}%, {total} tickets per 4 weeks, n = {n4} per window")
        for name, s in cases:
            one, pooled, sd = [], [], []
            for _ in range(4000):
                a, b = draw(n4), draw(n4)
                one.append(lift(s, a) < BASE_LIFT)
                v = lift(s, np.concatenate([a, b]))
                pooled.append(v < BASE_LIFT)
                sd.append(v)
            year = []                                # 13 windows of 4 weeks, checked every 4 weeks on the last 8 weeks
            for _ in range(400):
                w = [draw(n4) for _ in range(13)]
                year.append(any(lift(s, np.concatenate(w[k - 1:k + 1])) < BASE_LIFT for k in range(1, 13)))
            p1 = np.mean(one)
            if total == N and c == .1:
                R[("A", name)] = (100 * np.mean(pooled), 100 * np.mean(year))
            if " shuffled" not in name:              # failure cases are reported in section F, over many shuffles
                print(f"    {name:38s} lift 8 weeks: mean {np.mean(sd):+5.1f}, sd {np.std(sd):.1f} | fires: 8-week pooled "
                  f"{100 * np.mean(pooled):5.1f}% per check, {100 * np.mean(year):5.1f}% per year | "
                  f"two 4-week windows in a row {100 * p1 * p1:5.1f}%")

print("\nA2. ECE of the SQL rule, as good as in May, on control tickets (share of samples above 0.08)")
for label, n in (("8 weeks at 10% control", int(round(.1 * N * 2))), ("6 months at 10% control", int(round(.1 * MONTH * 6)))):
    v = np.array([ece(draw(n), rule) for _ in range(4000)])
    R[("ece", label)] = 100 * np.mean(v > .08)
    print(f"  {label}, n = {n}: median ECE {np.median(v):.3f}, above 0.08 in {100 * np.mean(v > .08):.1f}%")

print("\nReturn from the old order: nothing is shown, so all tickets of the last 4 weeks count; return needs lift >= 10")
for name, s in cases:
    for total in (N, MONTH):
        v = np.array([lift(s, draw(total)) for _ in range(2000)])
        if total == N:
            R[("B", name)] = 100 * np.mean(v >= RETURN_LIFT)
        print(f"  {name:38s} n = {total}: lift {v.mean():+5.1f} (sd {v.std():.1f}), return allowed {100 * np.mean(v >= RETURN_LIFT):5.1f}%")

# ---------------------------------------------------------------- C. fall-back while LightGBM is live
models = [("LightGBM as in May", gbm), ("better model, true lead +5", better(5)), ("better model, true lead +8", better(8))]
print("\nC. LightGBM live: back to the rule when lift < 5 or lead over the rule <= 0 (8 weeks of control tickets); B = 4000")
for name, s in models:
    print(f"  {name}: lead over the rule on all of May {p31(s, np.arange(N)) - p31(rule, np.arange(N)):+.1f}")
    for c in (.1, .2):
        n = int(round(c * MONTH * 2))
        fire, lead = [], []
        for _ in range(4000):
            i = draw(n)
            ld = p31(s, i) - p31(rule, i)
            lead.append(ld)
            fire.append(lift(s, i) < BASE_LIFT or ld <= 0)
        R[("C", name, c)] = 100 * np.mean(fire)
        print(f"    control {int(100 * c)}%, n = {n}: observed lead {np.mean(lead):+.1f} (sd {np.std(lead):.1f}), falls back {100 * np.mean(fire):.1f}% per check")

# ---------------------------------------------------------------- D. promotion gate on the control tickets of 3 months
print("\nD. Gate on control tickets pooled over several months (P@31% in place of P@50; thresholds unchanged); B = 2000")
print("   conditions: 1 P@31% >= 65; 2 >= rule + 5; 3 >= Logistic + 2; 4 ECE <= 0.08; 5 no location with >= 100 control tickets under half the overall recall")
models.append(("better model, true lead +10", better(10)))


def gate(s, idx):
    u = top(s, idx)
    hit = np.zeros(len(idx), bool)
    hit[u] = True
    late = y[idx] == 1
    p = 100 * y[idx][u].mean()
    overall = hit[late].mean()
    n_loc = np.bincount(loc[idx])
    big = np.flatnonzero(n_loc >= 100)
    ok5 = all(hit[late & (loc[idx] == k)].mean() >= .5 * overall for k in big if (late & (loc[idx] == k)).any())
    return (p >= 65, p - p31(rule, idx) >= 5, p - p31(lr, idx) >= 2, ece(idx, gbm) <= .08, ok5), len(big)


for label, n in (("3 months at 10% control", int(round(.1 * MONTH * 3))),
                 ("6 months at 10% control (the report's rule)", int(round(.1 * MONTH * 6))),
                 ("first 6 months: 3 at 20% control, 3 at 10%", int(round(.2 * MONTH * 3 + .1 * MONTH * 3)))):
    print(f"  {label}, n = {n}")
    for name, s in models:
        res = [gate(s, draw(n)) for _ in range(2000)]
        m = np.array([r[0] for r in res])
        R[("D", label[:7], name)] = 100 * m.all(1).mean()
        print(f"    {name:28s} pass each: " + " ".join(f"{i + 1}:{100 * m[:, i].mean():5.1f}%" for i in range(5))
              + f" | all five {100 * m.all(1).mean():5.1f}% | locations with >= 100 tickets, median {np.median([r[1] for r in res]):.0f}")

# ---------------------------------------------------------------- E. acceptance check of a refreshed rate table
raw = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
for col in ("opened_at", "resolved_at", "sys_updated_at"):
    raw[col + "_t"] = pd.to_datetime(raw[col].where(raw[col] != "?"), format="%d/%m/%Y %H:%M")
raw["pos"] = np.arange(len(raw))
ev = raw.sort_values(["sys_updated_at_t", "pos"], kind="stable")
opened = raw.groupby("number").opened_at_t.first()
resolved = raw.groupby("number").resolved_at_t.last()
x = ev.merge((opened + pd.Timedelta(hours=4)).rename("t0"), left_on="number", right_index=True)
snap = x[x.sys_updated_at_t <= x.t0].groupby("number").tail(1).set_index("number")
snap = snap[snap.priority.str[0].isin(["3", "4"]) & ~snap.incident_state.isin(["Resolved", "Closed"])]
t = pd.DataFrame({"g": snap.assignment_group, "sub": snap.subcategory})
t["opened"] = opened.reindex(t.index)
t["res"] = resolved.reindex(t.index)
t = t[t.res.notna()].copy()                                                  # as the reference cohort: resolved_at present
t["late"] = ((t.res - t.opened) > pd.Timedelta(hours=72)).astype(float)      
may = t.loc[d.number]                                                       # same order as the predictions


def table_scores(fit, labels, q):
    f = fit.assign(l=labels)
    pair, grp = f.groupby(["g", "sub"]).l.agg(["mean", "size"]), f.groupby("g").l.agg(["mean", "size"])
    P = pair.reindex(pd.MultiIndex.from_frame(q[["g", "sub"]]))
    G = grp.reindex(q.g)
    pm, pn, gm, gn = (v.to_numpy() for v in (P["mean"], P["size"].fillna(0), G["mean"], G["size"].fillna(0)))
    return np.where(pn >= 20, pm, np.where(gn >= 20, gm, f.l.mean())), pn, gn


def window(a, b):
    return t[(t.opened >= a) & (t.opened < b)]


cur_fit = window("2016-03-01", "2016-04-14")
cur, pn, gn = table_scores(cur_fit, cur_fit.late, may)
print(f"\nE. Rate table rebuilt from the event log: {len(cur_fit)} tickets, max difference from p_R2 on May {np.abs(cur - rule).max():.2e}")
print(f"  May tickets scored from the pair {100 * (pn >= 20).mean():.1f}%, from the group {100 * ((pn < 20) & (gn >= 20)).mean():.1f}%, "
      f"from the overall share {100 * ((pn < 20) & (gn < 20)).mean():.1f}%; mean score {100 * cur.mean():.1f}% against {100 * y.mean():.1f}% truly late")

cands = {}
for name, a, b in (("refreshed 1 Mar - 27 Apr", "2016-03-01", "2016-04-28"), ("refreshed 31 Mar - 27 Apr", "2016-03-31", "2016-04-28")):
    f = window(a, b)
    cands[name] = [table_scores(f, f.late, may)[0]]
f = window("2016-03-01", "2016-04-28")
cands["half of the labels shuffled"], cands["all labels shuffled (broken)"] = [], []
for name, share in (("half of the labels shuffled", .5), ("all labels shuffled (broken)", 1.0)):
    for _ in range(100):
        lab = f.late.to_numpy().copy()
        i = rng.choice(len(lab), int(share * len(lab)), replace=False)
        lab[i] = lab[rng.permutation(i)]
        cands[name].append(table_scores(f, lab, may)[0])
for name, v in cands.items():
    print(f"  {name:30s}: lift on all of May {np.mean([lift(s, np.arange(N)) for s in v]):+.1f}")
print("  share of checks that ACCEPT the new table (control tickets the table has not seen); B = 4000")
for c in (.1, .2):
    for weeks in (2, 4):
        n = int(round(c * MONTH * weeks / 4))
        print(f"  control {int(100 * c)}%, last {weeks} weeks, n = {n}")
        for name, v in cands.items():
            acc_lift, acc3, acc5 = [], [], []
            for _ in range(4000):
                i = draw(n)
                s = v[rng.integers(len(v))]
                a, b, base = p31(s, i), p31(cur, i), 100 * y[i].mean()
                acc_lift.append(a - base >= BASE_LIFT)
                acc3.append(a - base >= BASE_LIFT and a >= b - MARGIN)
                acc5.append(a - base >= BASE_LIFT and a >= b - 5)      # the report's rule, on the last 4 weeks
            R[("E", name, c, weeks)] = 100 * np.mean(acc5)
            print(f"    {name:30s} lift >= 5: {100 * np.mean(acc_lift):5.1f}% | and not under current - 3: {100 * np.mean(acc3):5.1f}% "
                  f"| and not under current - 5: {100 * np.mean(acc5):5.1f}%")

# ---------------------------------------------------------------- F. the two broken rankings, over many shuffles
rng_f = np.random.default_rng(2017)             # separate generator: the draws of sections A-E are not touched
n8 = 2 * int(round(.1 * N))                     # control tickets of 8 weeks at 10%, as in Table 26
print(f"\nF. Rule ranking broken in all 8 weeks, control 10%, n = {n8}: 200 different shuffles of the scores, 400 samples each")
for name, share in (("half of the scores shuffled", .5), ("all scores shuffled", 1.0)):
    lifts, fires = [], []
    for _ in range(200):
        s = rule.copy()
        i = rng_f.choice(N, int(share * N), replace=False)
        s[i] = s[rng_f.permutation(i)]
        lifts.append(lift(s, np.arange(N)))
        fires.append(np.mean([lift(s, rng_f.integers(0, N, n8)) < BASE_LIFT for _ in range(400)]))
    lifts, fires = np.array(lifts), 100 * np.array(fires)
    R[("F", share)] = (lifts.mean(), fires.mean())
    print(f"  {name:28s}: lift on all of May, mean {lifts.mean():+.1f} [{np.quantile(lifts, .025):+.1f}; {np.quantile(lifts, .975):+.1f}] | "
          f"rolls back per check, mean {fires.mean():.1f}% [{np.quantile(fires, .025):.1f}; {np.quantile(fires, .975):.1f}]")

# ---------------------------------------------------------------- table for the report (rules as stated there)
def pc(v):
    return f"{v:.1f}".replace(".", ",") + r"\%"


lead = lambda s: f"{p31(s, np.arange(N)) - p31(rule, np.arange(N)):.1f}".replace(".", ",")
rows = [
    (r"Lùi một bậc: hiệu số dưới 5 điểm, đối chứng 8 tuần (10\%)",
     f"Tốt như tháng 5: báo nhầm trong {pc(R[('A', 'SQL rule as in May')][1])} số năm mô phỏng. Khi cả 8 tuần đều hỏng "
     f"(trung bình 200 lần xáo điểm), mỗi lần xét phát hiện: hỏng hẳn (xáo mọi điểm, hiệu số quanh 0) {pc(R[('F', 1.0)][1])}; "
     f"hỏng một nửa (xáo nửa số điểm, hiệu số còn khoảng {R[('F', .5)][0]:.0f}) chỉ {pc(R[('F', .5)][1])}"),
    (r"Lùi khỏi LightGBM: thêm điều kiện không hơn luật SQL",
     f"Mô hình hơn luật khoảng 5 điểm: lùi nhầm {pc(R[('C', 'better model, true lead +5', .1)])} mỗi lần xét (10\\%); "
     f"hơn khoảng 8 điểm: {pc(R[('C', 'better model, true lead +8', .1)])}"),
    (r"Trở lại từ thứ tự cũ: hiệu số từ 10 điểm, mọi phiếu, 4 tuần",
     f"Tốt như tháng 5: được trở lại {pc(R[('B', 'SQL rule as in May')])}; xếp hạng hỏng: "
     f"{pc(R[('B', 'ranking broken (all scores shuffled)')])}"),
    (r"Cổng đổi sang LightGBM: đủ năm điều, đối chứng 6 tháng (10\%)",
     f"Như tháng 5 (hơn luật {lead(gbm)} điểm): qua {pc(R[('D', '6 month', 'LightGBM as in May')])}. Hơn khoảng 5 / 8 / 10 điểm: qua "
     f"{pc(R[('D', '6 month', 'better model, true lead +5')])} / {pc(R[('D', '6 month', 'better model, true lead +8')])} / "
     f"{pc(R[('D', '6 month', 'better model, true lead +10')])}"),
    (r"Nhận bảng tỉ lệ mới: đối chứng 4 tuần (10\%)",
     f"Bảng dựng từ cửa sổ khác (kém bảng cũ ít): nhận {pc(R[('E', 'refreshed 1 Mar - 27 Apr', .1, 4)])} và "
     f"{pc(R[('E', 'refreshed 31 Mar - 27 Apr', .1, 4)])}. Bảng hỏng (xáo hết nhãn): {pc(R[('E', 'all labels shuffled (broken)', .1, 4)])}"),
    (r"Đối chiếu, vì sao không lùi theo ECE: luật SQL tốt như tháng 5 mà ECE vẫn trên 0,08",
     f"Ở {pc(R[('ece', '8 weeks at 10% control')])} số mẫu đối chứng 8 tuần và {pc(R[('ece', '6 months at 10% control')])} số mẫu 6 tháng (10\\%)"),
]
out = [r"% generated by checks/monitoring_rules.py -- do not edit",
       r"\begin{table}[H]",
       r"\caption{Mô phỏng các luật ở mục \ref{sec:lui} trên phiếu tháng 5}\label{tab:sim}",
       r"\small", r"\begin{tabularx}{\linewidth}{L{6.2cm} Y}", r"\toprule", r"\hdr{Luật} & \hdr{Kết quả mô phỏng}\\", r"\midrule"]
out += [f"{a} & {b}\\\\" if False else a + " & " + b + r"\\" for a, b in rows]
out += [r"\bottomrule", r"\end{tabularx}",
        r"\par\smallskip{\footnotesize\raggedright Không huấn luyện mô hình; phiếu lấy lại có hoàn lại từ một tháng kiểm. "
        r"``Hơn khoảng $k$ điểm'' là mô hình giả lập (điểm của LightGBM cộng một phần kết quả thật), với hiệu chỉnh xác suất như đo ở tháng 5; "
        r"nó không nói LightGBM thật đạt được mức đó.\par}", r"\end{table}"]
open(sys.argv[3], "w", encoding="utf-8").write("\n".join(out) + "\n")
