"""The current order applied to the open queue, older tickets included (May 2016 weekdays, 13:00).
Usage: python -I open_queue.py incident_event_log.csv"""
import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
for c in ("opened_at", "resolved_at", "sys_updated_at"):
    df[c + "_t"] = pd.to_datetime(df[c].where(df[c] != "?"), format="%d/%m/%Y %H:%M")
df["mod"] = df.sys_mod_count.astype(int); df = df.sort_values(["number", "sys_updated_at_t", "mod"], kind="stable")
f = df.groupby("number").head(1).set_index("number"); l = df.groupby("number").tail(1).set_index("number")
d = pd.DataFrame({"o": f.opened_at_t, "r": l.resolved_at_t, "p": l.priority.str[0]})
d = d[(d.o >= "2016-03-01") & (d.o < "2016-06-01") & d.p.isin(["3", "4"]) & d.r.notna()]
d["late"] = (d.r - d.o) > pd.Timedelta(hours=72)
rng = np.random.default_rng(0); H = S = 0; left = []; rand = []; per = []
for day in pd.bdate_range("2016-05-02", "2016-05-31"):
    now = day + pd.Timedelta(hours=13); q = d[(d.o <= now) & (d.r > now)]
    age = (now - q.o).dt.total_seconds() / 3600; q = q[(age >= 4) & (age < 72)]
    top = q.sort_values(["p", "o"], kind="stable").head(50)
    H += top.late.sum(); S += len(top); left += list(72 - (now - top.o).dt.total_seconds() / 3600); per.append(top.late.mean() - q.late.mean())
    rand.append([q.sample(min(50, len(q)), random_state=int(rng.integers(1e9))).late.sum() for _ in range(200)])
rand = np.array(rand).sum(0) / S
print(f"rule top-50: {100*H/S:.1f}% will be late ({H}/{S}); random 50 from the same queue {100*rand.mean():.1f}% (95% {100*np.quantile(rand,.025):.1f}-{100*np.quantile(rand,.975):.1f}); days rule better {sum(x>0 for x in per)}/{len(per)}")
print(f"hours left to the 72 h mark for what the rule picks: median {np.median(left):.0f}, share with less than 24 h left {100*np.mean(np.array(left)<24):.0f}%")
