"""Derived numbers quoted in the report. Inputs: dataset counts (dataset_numbers_stdout.txt, same definitions as
protocol_mirror_counts_stdout.txt), public list
prices (Azure retail price API, southeastasia, Linux, accessed 2026-12-28) and stated ASSUMPTIONS.
Usage: python derived_numbers.py > derived_numbers_stdout.txt
"""
from math import ceil, sqrt
from statistics import NormalDist

# measured (dataset_numbers_stdout.txt)
MAY_N, MAY_LATE = 7308, 1792          # P3-4 incidents opened May 2016 (born-resolved count as on time), late >72h
MAY_WEEKDAYS = 22
EVENTS_PER_MONTH, BYTES_PER_EVENT = 44499, 326.1
CAND_MARAPRMAY = 12915                # population at +4h (values known at t), Mar-May
RULE_MAY, RANDOM_MAY = 591 / 1078, 0.569   # current order on new tickets; random, same pooling
RULE_SQL = 757 / 1078                 # SQL rule, offline May (03_derived/metrics.json: R.R2.precision_at_50)
LATE_CAND_DAY = 84                    # median late tickets per daily list, April-May
GROUP_MIN, GROUP_MAX = 29.8, 97.4     # late share of assignment groups with >=100 tickets
COST_LATE = 20.0                      # ASSUMED cost of one late incident, USD
PEAK_EVENTS_MIN, PEAK_SCORE_BATCH = 420, 12   # busiest minute; busiest 5-minute batch
# assumptions
TARGET = 0.22                         # late share target
K, REVIEW_MIN = 50, 5                 # incidents reviewed per day, minutes each
OPS_FTE, HOURS_FTE, WAGE = 0.25, 168, 8.0   # operations effort, USD per hour
HOLDOUT = (0.10, 0.20)
# list prices, USD per hour
B2SV2, B4SV2, HOURS_MONTH = 0.106, 0.211, 730

p0 = MAY_LATE / MAY_N
avoided = MAY_LATE - TARGET * MAY_N
print(f"baseline late share {100*p0:.2f}% ({MAY_LATE}/{MAY_N}); target {100*TARGET:.0f}%")
print(f"relative reduction {100*(p0-TARGET)/p0:.1f}%; late incidents to avoid per month {avoided:.1f}; per May weekday {avoided/MAY_WEEKDAYS:.1f}")
for name, prec in (("current order on new tickets", RULE_MAY), ("random May", RANDOM_MAY), ("gate 65%", 0.65), ("SQL rule, offline", RULE_SQL), ("target 75%", 0.75)):
    hits = K * prec
    print(f"  precision@{K} {100*prec:.1f}% ({name}): correct flags per day {hits:.1f}; rescue rate needed {100*avoided/MAY_WEEKDAYS/hits:.1f}%")

print("\ncapacity: review hours per day", round(K * REVIEW_MIN / 60, 2), "per month", round(K * REVIEW_MIN / 60 * MAY_WEEKDAYS, 1))

batch = (B4SV2 + B2SV2) * HOURS_MONTH
stream = batch + 3 * B2SV2 * HOURS_MONTH
print(f"\ninfra per month: micro-batch 1xB4s_v2+1xB2s_v2 = {batch:.1f} USD; streaming adds 3xB2s_v2 brokers = {stream:.1f} USD; extra {stream-batch:.1f} USD/month, {12*(stream-batch):.0f} USD/year")
review_h = K * REVIEW_MIN / 60 * MAY_WEEKDAYS
ops_h = OPS_FTE * HOURS_FTE
cost = batch + (review_h + ops_h) * WAGE
print(f"monthly cost: infra {batch:.1f} + (review {review_h:.1f} h + ops {ops_h:.1f} h) x {WAGE} USD = {cost:.1f} USD")
print(f"break-even cost of one late incident = {cost:.1f} / {avoided:.1f} = {cost/avoided:.2f} USD")
for c in (5, 20):
    print(f"  net value per month if one late incident costs {c} USD: {avoided*c-cost:.0f} USD")
c_view = REVIEW_MIN / 60 * WAGE
print(f"threshold p* = C_view/(r*C_late): C_view {c_view:.3f} USD, C_late {COST_LATE:.0f} USD, ratio {COST_LATE/c_view:.0f}, r 0.3 -> p* = {c_view/(0.3*COST_LATE):.2f}")

print("\nA/B sample size, two-sided alpha 0.05, power 0.80, p control", round(p0, 4), "vs treated", TARGET)
za, zb = NormalDist().inv_cdf(0.975), NormalDist().inv_cdf(0.80)
p1, p2 = p0, TARGET
for f in HOLDOUT:
    k = (1 - f) / f                       # treated per control
    pbar = (p1 + k * p2) / (1 + k)
    n_c = (za * sqrt((1 + 1 / k) * pbar * (1 - pbar)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2) / k)) ** 2 / (p1 - p2) ** 2
    n_t = n_c * k
    total = ceil(n_c) + ceil(n_t)
    print(f"  holdout {100*f:.0f}%: control {ceil(n_c)}, treated {ceil(n_t)}, total {total}, months at {MAY_N}/month = {total/MAY_N:.1f}")

hours = 22 * 12
print(f"\navailability 99.5% of {hours} working hours/month allows {hours*0.005:.2f} h = {hours*0.005*60:.0f} min down")
print(f"decision window after +4h: {72-4} h; 5 min schedule = {100*5/60/68:.2f}% of it; 24 h batch = {100*24/68:.0f}%")
print(f"busiest minute {PEAK_EVENTS_MIN} events = {PEAK_EVENTS_MIN/60:.1f}/s; design 10/s = {10/(PEAK_EVENTS_MIN/60):.1f}x; "
      f"drain time at 10/s = {PEAK_EVENTS_MIN/10:.0f} s")
print(f"busiest 5-minute scoring batch {PEAK_SCORE_BATCH} tickets; at 10/s = {PEAK_SCORE_BATCH/10:.1f} s")
ev_year = EVENTS_PER_MONTH * 12
raw = ev_year * BYTES_PER_EVENT / 1e6
print(f"events/year {ev_year}; raw CSV-equivalent {raw:.0f} MB/year; x5 database overhead (assumption) {raw*5/1000:.2f} GB/year; 24 months {2*raw*5/1000:.1f} GB")
cand_m = CAND_MARAPRMAY / 3
print(f"predictions/month {cand_m:.0f}; at 2 KB each (assumption) {cand_m*12*2/1024:.0f} MB/year")

print("\nFMEA RPN = severity x likelihood x detection (1-10, assumed scores)")
fmea = [("feedback loop", 7, 7, 7), ("leakage of future fields", 8, 4, 7), ("drift/policy change", 6, 6, 5),
        ("focused mistakes on one site", 6, 4, 6), ("alert fatigue", 7, 5, 4), ("lost webhook", 5, 5, 4),
        ("missing assignment group spike", 5, 5, 3), ("scoring service down", 4, 3, 2)]
for n, s, l, d in sorted(fmea, key=lambda x: -x[1] * x[2] * x[3]):
    print(f"  {n}: {s}x{l}x{d} = {s*l*d}")
print(f"\ngroup late-share spread at t: {GROUP_MAX} - {GROUP_MIN} = {GROUP_MAX-GROUP_MIN:.1f} points")
print(f"current order on new tickets minus random, May: {100*(RULE_MAY-RANDOM_MAY):.1f} points")

print(f"\nmistakes per day at K=50 (median list with {LATE_CAND_DAY} late tickets)")
for prec in (0.65, 0.75):
    tp = K * prec
    print(f"  precision {100*prec:.0f}%: false alarms {K-tp:.1f}; late not in the list {LATE_CAND_DAY-tp:.1f}")
print(f"false alarm review time at 75%: {(K*0.25)*REVIEW_MIN:.0f} minutes per day")

# illustrative monthly damage for section 1.1 (cost per late ticket is an ASSUMPTION, not a source)
late_may, c_late_example = MAY_LATE, COST_LATE
print(f"illustrative damage: {late_may} late tickets (May) x {c_late_example:.0f} USD (assumed) = {late_may * c_late_example:,.0f} USD/month")

# control-group metric: within the control group take the same SHARE of each day as the daily list takes of all tickets
MEDIAN_LIST_POOL = 160                # median tickets per daily list, April-May
PER_MONTH = CAND_MARAPRMAY / 3
q = K / MEDIAN_LIST_POOL
print(f"\ncontrol group: list share of a median day {K}/{MEDIAN_LIST_POOL} = {100*q:.0f}%")
for f in (0.20, 0.10):
    n4w = f * PER_MONTH          # about four weeks
    top = q * n4w
    print(f"  {100*f:.0f}% control: {n4w:.0f} tickets per 4 weeks, top share {top:.0f} tickets, std. error at 0.65 = {100*sqrt(0.65*0.35/top):.1f} points")
print(f"treated list: model 75% right, needed rescue rate {100*avoided/MAY_WEEKDAYS/(K*0.75):.1f}% -> observed late share in list {100*0.75*(1-avoided/MAY_WEEKDAYS/(K*0.75)):.1f}%")
print(f"std. error of precision 0.65 with 1078 picks = {100*sqrt(0.65*0.35/1078):.1f} points")
