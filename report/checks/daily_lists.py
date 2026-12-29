"""Separate recount of the daily lists and splits of block R, written from the text of the protocol. Counts only.
Usage: python -I daily_lists.py incident_event_log.csv"""
import sys
from datetime import datetime, timedelta
import csv
from collections import defaultdict

H4, H72 = timedelta(hours=4), timedelta(hours=72)
DONE = {'Resolved', 'Closed'}
def ts(s): return None if s == '?' else datetime.strptime(s, '%d/%m/%Y %H:%M')

rows = defaultdict(list)
with open(sys.argv[1], encoding='utf-8', newline='') as f:
    for i, r in enumerate(csv.DictReader(f)):
        rows[r['number']].append((ts(r['sys_updated_at']), i, r))
T = {}
for n, ev in rows.items():
    o = ts(ev[0][2]['opened_at']); res = ts(ev[-1][2]['resolved_at'])
    T[n] = dict(o=o, res=res, ev=ev)                       # file order inside a ticket is kept, as the protocol says "last row"

def asof(n, t):
    """last row in file order among rows with sys_updated_at <= t"""
    last = None
    for u, i, r in T[n]['ev']:
        if u <= t: last = r
    return last

pop, nolog, nolabel = [], 0, 0
for n, d in T.items():
    if not (datetime(2016, 3, 1) <= d['o'] < datetime(2016, 6, 1)): continue
    t = d['o'] + H4; r = asof(n, t)
    if r is None: nolog += 1; continue
    if r['priority'][0] not in '34' or r['incident_state'] in DONE: continue
    if d['res'] is None: nolabel += 1; continue
    pop.append(dict(n=n, o=d['o'], t=t, late=(d['res'] - d['o']) > H72, p=r['priority'], g=r['assignment_group'], s=r['subcategory'], loc=r['location']))
print('population', len(pop), 'late', sum(x['late'] for x in pop), '| no log row at t', nolog, '| no resolved_at', nolabel)
def rng(a, b): return [x for x in pop if a <= x['o'] < b]
D = datetime
FIT, VAL, TEST = rng(D(2016, 3, 1), D(2016, 4, 14)), rng(D(2016, 4, 17), D(2016, 4, 28)), rng(D(2016, 5, 1), D(2016, 6, 1))
for k, v in (('FIT', FIT), ('VAL', VAL), ('TEST', TEST)): print(k, len(v), f"{100*sum(x['late'] for x in v)/len(v):.1f}% late")

def workday(t, cut=19):
    """working day D whose window (cut of previous working day, cut of D] contains t"""
    d = datetime(t.year, t.month, t.day)
    while True:
        if d.weekday() < 5 and t <= d + timedelta(hours=cut): return d
        d += timedelta(days=1)
def lists(src, a, b, cut=19):
    L = defaultdict(list)
    for x in src:
        w = workday(x['t'], cut)
        if a <= w < b: L[w].append(x)
    return L
def report(name, L):
    n = sum(map(len, L.values())); late = sum(x['late'] for v in L.values() for x in v)
    picks = sum(min(50, len(v)) for v in L.values()); exp = sum(min(50, len(v)) * sum(x['late'] for x in v) / len(v) for v in L.values())
    best = sum(min(50, len(v), sum(x['late'] for x in v)) for v in L.values()); hit = 0; rd = []; ceil = []
    for v in L.values():
        top = sorted(v, key=lambda x: (x['p'], x['o'], x['n']))[:50]; h = sum(x['late'] for x in top); y = sum(x['late'] for x in v); hit += h
        if y: rd.append(h / y); ceil.append(min(50, y) / y)
    print(f"{name}: days {len(L)} tickets {n} late {late} picks {picks} (days under 50: {sum(len(v) < 50 for v in L.values())}) | random {100*exp/picks:.1f}% | priority-then-oldest {hit}/{picks} = {100*hit/picks:.1f}% | "
          f"recall mean {100*sum(rd)/len(rd):.1f} pooled {100*hit/late:.1f} | ceiling mean {100*sum(ceil)/len(ceil):.1f} pooled {100*best/late:.1f} | best {best} = {100*best/picks:.1f}%")
    return n, late, picks, hit, best
MAY = lists(TEST, D(2016, 5, 1), D(2016, 6, 1)); report('protocol list, TEST tickets only', MAY)
print('  TEST tickets on the 1 June list', sum(workday(x['t']) >= D(2016, 6, 1) for x in TEST))
print('  first three lists', [(w.strftime('%a %d/%m'), len(v), sum(x['late'] for x in v)) for w, v in sorted(MAY.items())[:3]])

print('\n-- edge of the first list: tickets opened before 1 May whose t falls in the window of 2 May (window opens Fri 29/4 19:00)')
FULL = lists(pop, D(2016, 5, 1), D(2016, 6, 1)); w = min(FULL)
extra = [x for x in FULL[w] if x['o'] < D(2016, 5, 1)]
print('  window day', w.strftime('%a %d/%m/%Y'), '| in the list by definition', len(FULL[w]), '| scored by the protocol', len(MAY[w]), '| left out', len(extra), 'late', sum(x['late'] for x in extra), '| opened', min(x['o'] for x in extra) if extra else None, 'to', max(x['o'] for x in extra) if extra else None)
report('  same metric with the full 2 May list', FULL)
one = {w: MAY[w]}; two = {w: FULL[w]}; report('  2 May only, protocol', one); report('  2 May only, full', two)

print('\n-- NF-05 locations')
c = defaultdict(int); cl = defaultdict(int); ct = defaultdict(int)
for x in TEST: ct[x['loc']] += 1
for v in MAY.values():
    for x in v: c[x['loc']] += 1; cl[x['loc']] += x['late']
for l in sorted((l for l in ct if ct[l] >= 100), key=lambda l: -ct[l]): print('  ', l, 'TEST', ct[l], '| in lists', c[l], 'late', cl[l])

print('\n-- R2 fallbacks')
def table(src, key):
    q = defaultdict(int)
    for x in src: q[key(x)] += 1
    return q
pair = table(FIT, lambda x: (x['g'], x['s'])); grp = table(FIT, lambda x: x['g'])
small = sum(pair.get((x['g'], x['s']), 0) < 20 for x in TEST); both = sum(pair.get((x['g'], x['s']), 0) < 20 and grp.get(x['g'], 0) < 20 for x in TEST)
print('   pairs in FIT', len(pair), 'under 20:', sum(v < 20 for v in pair.values()), f"({100*sum(v < 20 for v in pair.values())/len(pair):.1f}%) | TEST tickets on the group rate or lower {small} ({100*small/len(TEST):.1f}%), of which on the overall rate {both}")

print('\n-- ties at the opening minute')
q = defaultdict(int)
for x in TEST: q[x['o']] += 1
print('   TEST tickets sharing an opening minute', sum(v for v in q.values() if v > 1), 'of', len(TEST))
inl = defaultdict(int)
for w0, v in MAY.items():
    for x in v: inl[(w0, x['o'])] += 1
print('   same, inside the same daily list', sum(v for v in inl.values() if v > 1), 'of', sum(map(len, MAY.values())))

print('\n-- overall late rate, last priority 3-4, all tickets opened in the month')
for m in (3, 4, 5):
    sel = [d for d in T.values() if d['o'].year == 2016 and d['o'].month == m and d['ev'][-1][2]['priority'][0] in '34']
    l = sum(d['res'] is not None and d['res'] - d['o'] > H72 for d in sel); k = sum(d['res'] is None for d in sel)
    print(f"   month {m}: {l}/{len(sel)} = {100*l/len(sel):.1f}% | without resolved_at {k} | old denominator {len(sel)-k} -> {100*l/(len(sel)-k):.1f}%")
sel = [d for d in T.values() if d['res'] is None]
r0 = sum(any(r['incident_state'] in DONE and u <= d['o'] for u, i, r in d['ev']) for d in sel)
late_open = sum(max(u for u, i, r in d['ev'] if True) is not None and not any(r['incident_state'] in DONE and u - d['o'] <= H72 for u, i, r in d['ev']) for d in sel)
print('   all priorities without resolved_at', len(sel), '| Resolved/Closed at the opening minute', r0, '| not Resolved/Closed within 72 h', late_open)
