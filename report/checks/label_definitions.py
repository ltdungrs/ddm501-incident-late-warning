"""Two ways to define "late": final resolved_at, or the state 72 h after opening. Which tickets differ. Counts only.
Usage: python -I label_definitions.py incident_event_log.csv"""
import csv, sys
from collections import Counter, defaultdict
from datetime import datetime as D, timedelta as TD
from statistics import median, mean
DONE = {'Resolved', 'Closed'}; H = lambda x: TD(hours=x)
def ts(s): return None if s == '?' else D.strptime(s, '%d/%m/%Y %H:%M')
ev = defaultdict(list)
with open(sys.argv[1], encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f): ev[r['number']].append((ts(r['sys_updated_at']), r))
O = {n: ts(e[0][1]['opened_at']) for n, e in ev.items()}; R = {n: ts(e[-1][1]['resolved_at']) for n, e in ev.items()}
def asof(n, t):
    last = None
    for u, r in ev[n]:
        if u <= t: last = r
    return last
def differs(n):
    if R[n] is None or R[n] - O[n] <= H(72): return False
    s = asof(n, O[n] + H(72)); return s is not None and s['incident_state'] in DONE
scope = [n for n in ev if D(2016, 3, 1) <= O[n] < D(2016, 6, 1) and ev[n][-1][1]['priority'][0] in '34']
dif = [n for n in scope if differs(n)]
def reopened(n):
    seen = False
    for u, r in ev[n]:
        if r['incident_state'] in DONE: seen = True
        elif seen: return True
    return False
print('differing tickets', len(dif), '| left Resolved/Closed again after the 72 h mark', sum(reopened(n) for n in dif), '| final reopen_count > 0', sum(int(ev[n][-1][1]['reopen_count']) > 0 for n in dif))
print('reopen_count of the last row', dict(Counter(ev[n][-1][1]['reopen_count'] for n in dif)))
for n in dif[:3]:
    print('  ', n, 'opened', O[n], 'resolved_at', R[n], 'hours', round((R[n] - O[n]).total_seconds() / 3600, 1)); 
    for u, r in ev[n][:9]: print('      ', u, '+%.1f h' % ((u - O[n]).total_seconds() / 3600), r['incident_state'], 'reopen', r['reopen_count'])
may = [n for n in scope if O[n] >= D(2016, 5, 1)]; dm = sum(differs(n) for n in may); late = sum(R[n] is not None and R[n] - O[n] > H(72) for n in may)
print(f'May: {late}/{len(may)} = {100*late/len(may):.2f}% by resolved_at, {late-dm}/{len(may)} = {100*(late-dm)/len(may):.2f}% by state at 72 h; difference {dm} tickets = {100*dm/len(may):.2f} points; to reach 22% one must avoid {late-0.22*len(may):.1f} or {late-dm-0.22*len(may):.1f}')
print('\nblock R population at +4 h')
for nm, a, b in (('FIT', D(2016, 3, 1), D(2016, 4, 14)), ('VAL', D(2016, 4, 17), D(2016, 4, 28)), ('TEST', D(2016, 5, 1), D(2016, 6, 1))):
    P = []
    for n in ev:
        if a <= O[n] < b and R[n] is not None:
            s = asof(n, O[n] + H(4))
            if s and s['priority'][0] in '34' and s['incident_state'] not in DONE: P.append(n)
    k = [n for n in P if differs(n)]
    first = [min(u for u, r in ev[n] if u > O[n] + H(72) and r['incident_state'] not in DONE) for n in k if any(u > O[n] + H(72) and r['incident_state'] not in DONE for u, r in ev[n])]
    print(f'  {nm}: {len(P)} tickets, late by resolved_at {sum(R[n]-O[n] > H(72) for n in P)}, of which already Resolved/Closed at 72 h {len(k)} ({100*len(k)/len(P):.2f}%)')
print('\nload of the assignment group at t (all priorities, other tickets), mean over the block R population by opening week: the log starts', min(O.values()))
E = sorted(((u, i, n, r['assignment_group'], r['incident_state'] in DONE) for i, (n, u, r) in enumerate((n, u, r) for n, e in ev.items() for u, r in e)), key=lambda z: (z[0], z[1]))
Q = sorted((O[n] + H(4), n) for n in ev if D(2016, 3, 1) <= O[n] < D(2016, 6, 1)); cur = {}; load = Counter(); j = 0; W = defaultdict(list)
for t, n in Q:
    while j < len(E) and E[j][0] <= t:
        _, _, m, g, done = E[j]; j += 1
        if m in cur: load[cur[m]] -= 1; del cur[m]
        if not done and g != '?': cur[m] = g; load[g] += 1
    s = asof(n, t)
    if s is None or s['priority'][0] not in '34' or s['incident_state'] in DONE or R[n] is None: continue
    g = s['assignment_group']; W[(O[n] - D(2016, 2, 29)).days // 7].append(0 if g == '?' else load[g] - (cur.get(n) == g))
print('  ', {(D(2016, 2, 29) + TD(days=7 * w)).strftime('%d/%m'): round(mean(v)) for w, v in sorted(W.items())})
