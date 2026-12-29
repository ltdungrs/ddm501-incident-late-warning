"""Counts only, no model. Report numbers recounted with the protocol definitions (values known at t, 19:00-19:00 daily list,
full denominator for overall late rates). Usage: count_report_mirror.py incident_event_log.csv"""
import sys, numpy as np, pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str).replace('?',np.nan)
for c in ('opened_at','resolved_at','closed_at','sys_updated_at'): d[c]=pd.to_datetime(d[c],format='%d/%m/%Y %H:%M')
g=d.groupby('number',sort=False); O=g.opened_at.first(); R=g.resolved_at.last(); K=50; H=lambda h:pd.Timedelta(hours=h)
fr=d[d.incident_state.isin(['Resolved','Closed'])].groupby('number').sys_updated_at.min()
END=R.fillna(fr)                      # tickets without resolved_at: first Resolved/Closed event in the log
LATE=(END-O)>H(72); med=lambda x: float(np.median(list(x))); pc=lambda a,b:f'{a}/{b} = {100*a/b:.1f}%'
def at(h):
    t=d.number.map(O)+H(h); a=d[d.sys_updated_at<=t].groupby('number',sort=False).tail(1).set_index('number').copy()
    a['o']=O; a['t']=a.o+H(h); a['late']=LATE; a['lab']=R.notna()
    return a[(a.o>='2016-03-01')&(a.o<'2016-06-01')&a.priority.str[0].isin(['3','4'])]
print('## A. overall late rate, final priority 3-4, all tickets (no resolved_at -> first Resolved/Closed event)')
fin=g.priority.last().str[0].isin(['3','4'])&(O>='2016-03-01')&(O<'2016-06-01'); m=O.dt.month
u=fin&R.isna(); print(' without resolved_at',int(u.sum()),'| already Resolved/Closed at the opening minute',int((u&(fr<=O)).sum()),'| late among them',int((u&LATE).sum()))
print(' all',pc(int(LATE[fin].sum()),int(fin.sum())),{k:pc(int(LATE[fin&(m==k)].sum()),int((fin&(m==k)).sum())) for k in (3,4,5)})
am=fin&m.isin([4,5]); x=am&(END>O); print(' 0 h column, Apr-May: not finished at opening',pc(int(x.sum()),int(am.sum())),'late among them',pc(int((x&LATE).sum()),int(x.sum())))
print('## B. choice of prediction time, opened Apr-May, denominator = all P3-4 tickets with a record by t')
for h in (1,4,24):
    a=at(h); a=a[a.o>='2016-04-01']; e=a[~a.incident_state.isin(['Resolved','Closed'])&a.lab]; print(f' h={h}: open',pc(len(e),len(a)),'| late among open',pc(int(e.late.sum()),len(e)))
a=at(4); e=a[~a.incident_state.isin(['Resolved','Closed'])&a.lab].copy(); e['m']=e.o.dt.month
print('## C. population at t = +4 h, Mar-May:',pc(int(e.late.sum()),len(e)),{int(k):pc(int(x.late.sum()),len(x)) for k,x in e.groupby('m')},'per month',round(len(e)/3))
un=a[~a.incident_state.isin(['Resolved','Closed'])&~a.lab]; print(' eligible tickets without resolved_at (excluded):',len(un))
hr=e.t.dt.floor('h').value_counts(); print(' reaching t per active hour: median',med(hr),'max',hr.max())
# daily list of working day D: t in (19:00 of the previous working day, 19:00 of D]
def wday(t):
    x=t.dt.normalize()+pd.to_timedelta((t>t.dt.normalize()+H(19)).astype(int),unit='D')
    return x+pd.to_timedelta(x.dt.weekday.map({5:2,6:1}).fillna(0),unit='D')
e['day']=wday(e.t); e['num']=e.index
def day(n,x):
    q=x.groupby('day').late.agg(['size','sum']); top=x.sort_values(['priority','o','num'],kind='stable').groupby('day').head(K); h=top.groupby('day').late.sum().reindex(q.index); cap=np.minimum(q['sum'],K); sh=np.minimum(q['size'],K); rnd=(sh*q['sum']/q['size']).sum()/sh.sum()
    print(f" {n}: days {len(q)}, tickets {len(x)}, late {pc(int(x.late.sum()),len(x))}, per day median {med(q['size'])} min {q['size'].min()} max {q['size'].max()}, late per day median {med(q['sum'])} max {q['sum'].max()}, days under 50: {(q['size']<K).sum()}")
    print(f"   picks {sh.sum()} | random 50 a day {100*rnd:.1f}% | fixed order (priority, then opened first) {pc(int(top.late.sum()),len(top))} | its recall day mean {100*(h/q['sum']).mean():.1f}% pooled {100*top.late.sum()/x.late.sum():.1f}% | recall ceiling day mean {100*(cap/q['sum']).mean():.1f}% pooled {100*cap.sum()/q['sum'].sum():.1f}% | best hits {cap.sum()} = precision {100*cap.sum()/sh.sum():.1f}%")
    return cap.sum(),sh.sum()
print('## D. daily list, 19:00-19:00 of working days'); day('Apr-May',e[(e.day>='2016-04-01')&(e.o>='2016-04-01')&(e.day<'2016-06-01')]); M=e[(e.o>='2016-05-01')&(e.day<'2016-06-01')]; cap,pk=day('May (TEST)',M)
for p in (.65,.75): print(f'   Precision@50 {p:.2f} = {p*pk:.0f} hits = {100*p*pk/cap:.1f}% of the pooled recall ceiling')
print('   TEST tickets whose list day is 1 June (scored for ECE and PR-AUC, not for Precision@50):',int(((e.o>='2016-05-01')&(e.day>='2016-06-01')).sum()))
AM=e[(e.o>='2016-04-01')&(e.day<'2016-06-01')]; c=AM.t-AM.day
for z in (7,8,12,15,17,18,19): print(f'   share of the day list present by {z}:00 = {100*(c<=H(z)).mean():.1f}%, median tickets {med((c<=H(z)).groupby(AM.day).sum())}')
v=M.location.value_counts(); print('   NF-05 locations with >=100 tickets in the May lists',{l:(int(v[l]),int(M[M.location==l].late.sum())) for l in v[v>=100].index},'(tickets, late)')
T=e[e.o>='2016-05-01'].location.value_counts(); print('   same, all TEST tickets',T[T>=100].to_dict())
print('## E. signal, Apr-May'); z=e[e.o>='2016-04-01']
for col in ('assignment_group','subcategory','location'):
    x=z.groupby(col).late.agg(['size','mean']); x=x[x['size']>=100]['mean']*100; print(f' {col}: {len(x)} values with >=100 tickets, late {x.min():.1f}% .. {x.max():.1f}%, median {x.median():.1f}%')
print('## F. sparsity of (group, subcategory)'); k=lambda x:x.assignment_group.fillna('?')+'|'+x.subcategory.fillna('?')
for nm,x in (('Mar-Apr',e[e.m<5]),('FIT, used by R2',e[e.o<'2016-04-14'])):
    q=k(x).value_counts(); y=k(e[e.m==5]).map(q).fillna(0); print(f' {nm}: pairs {len(q)}, under 20 tickets',pc(int((q<20).sum()),len(q)),'| May tickets in such pairs',pc(int((y<20).sum()),len(y)))
print('## G. cost threshold p* = C_view/(r*C_late): C_view = 5 min x 8 USD/h =',round(5/60*8,3),'USD; C_late = 20 USD; ratio',round(20/(5/60*8),1),'; r = 0.3 -> p* =',round((5/60*8)/(.3*20),3))
print('## H. effect of the list definition on the random baseline (same formula)'); Q=e[e.o>='2016-05-01'].copy(); Q['day']=Q.t.dt.normalize(); Q=Q[(Q.day.dt.weekday<5)&(Q.day<'2016-06-01')]; day('May, calendar weekday of t (round 1 definition)',Q)
w=R.isna(); print('## I. all priorities: no resolved_at',int(w.sum()),'| Resolved/Closed at the opening minute',int((w&(fr<=O)).sum()),'| first Resolved/Closed event later than 72 h',int((w&LATE).sum()))
