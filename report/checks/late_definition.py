import csv, sys, datetime as dt
from collections import defaultdict
def p(s):
    return None if s in ('', '?') else dt.datetime.strptime(s, '%d/%m/%Y %H:%M')
ev = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], encoding='utf-8')):
    ev[r['number']].append(r)
tot, late = defaultdict(int), defaultdict(int)
for n, rows in ev.items():
    rows.sort(key=lambda r: (int(r['sys_mod_count']), p(r['sys_updated_at'])))
    o = p(rows[-1]['opened_at'])
    if rows[-1]['priority'][0] not in '34' or o.year != 2016 or o.month not in (3, 4, 5):
        continue
    ra = p(rows[-1]['resolved_at'])
    for k in (o.month, 'all'):
        tot[k] += 1
        late[k] += ra is not None and (ra - o).total_seconds() > 72 * 3600
print('rule: late = last-logged resolved_at - opened_at > 72 h; missing resolved_at = on time')
for k in (3, 4, 5, 'all'):
    print(k, late[k], '/', tot[k], '= %.2f%%' % (100 * late[k] / tot[k]))
