"""Counts only, no model. Design numbers for protocol_lock.md. Usage: count_design.py incident_event_log.csv"""
import sys, math, pandas as pd, numpy as np
d=pd.read_csv(sys.argv[1],dtype=str).replace('?',np.nan); f=lambda c: pd.to_datetime(d[c],format='%d/%m/%Y %H:%M')
for c in ('opened_at','resolved_at','closed_at','sys_updated_at','sys_created_at'): d[c]=f(c)
print('## 1. Fatimah: confusion counts implied by the published table (test = 27715 rows, 69 positives)')
P,N=69,27715-69
for n,acc,auc,pr,rc,tp,fp in (('XGB',.9998,.9854,.9437,.9710,67,4),('DT',.9818,.9331,.1095,.8841,61,496),('RF',.9957,.9184,.3515,.8406,58,107),('LR',.6910,.6283,.0045,.5652,39,8534)):
    print(n,f'tp={tp} fp={fp} fn={P-tp} tn={N-fp} | acc {(tp+N-fp)/(P+N):.4f} vs {acc} | prec {tp/(tp+fp):.4f} vs {pr} | rec {tp/P:.4f} vs {rc} | balanced acc {(tp/P+1-fp/N)/2:.4f} vs published ROC AUC {auc}')
print(f'majority baseline accuracy {N/(P+N):.4f}; SE recall {math.sqrt(.971*.029/69):.4f}; SE precision {math.sqrt(.9437*.0563/71):.4f}')
print('## 2. back-filled test: share of incidents whose value ever changes / first event already filled')
g=d.groupby('number',sort=False); first=g.nth(0)
for c in d.columns:
    if c=='number': continue
    print(f'{c}: changes {100*(d[c].fillna("NA").astype(str).groupby(d.number).nunique()>1).mean():.1f}% | filled at first event {100*first[c].notna().mean():.1f}%')
print('## 3. reference setting, prediction time t = opened_at + 4 h')
o=g.opened_at.first(); r=g.resolved_at.last(); t=o+pd.Timedelta(hours=4)
d['t']=d.number.map(t); print('sys_updated_at monotone inside incident',(g.sys_updated_at.apply(lambda s:s.is_monotonic_increasing)).mean())
a=d[d.sys_updated_at<=d.t].groupby('number').nth(-1).set_index('number'); print('incidents with a log record by t',len(a),'of',len(o))
w=(o>='2016-03-01')&(o<'2016-06-01'); print('opened Mar-May',int(w.sum()),'| of them no record by t',int((w&~o.index.isin(a.index)).sum()))
a=a[w.reindex(a.index)]; print('as-of state',a.incident_state.value_counts().to_dict()); print('as-of priority',a.priority.value_counts().to_dict())
last=g.nth(-1).set_index('number'); print('priority as-of differs from final',int((a.priority!=last.priority.reindex(a.index)).sum()))
e=a[a.priority.str[0].isin(['3','4'])&~a.incident_state.isin(['Resolved','Closed'])].copy(); e['o']=o; e['r']=r
print('eligible (P3/P4, not Resolved/Closed at t)',len(e),'| no resolved_at',int(e.r.isna().sum()),'| resolved_at <= t although state open',int((e.r<=e.o+pd.Timedelta(hours=4)).sum()))
e['late']=((e.r-e.o)>pd.Timedelta(hours=72)); L=e[e.r.notna()]
cl=g.closed_at.last().reindex(e.index); nr=e[e.r.isna()]; print('no resolved_at: closed later than 72 h',round(((cl[nr.index]-nr.o)>pd.Timedelta(hours=72)).mean(),3),'last state seen before closing',d[d.number.isin(nr.index)&(d.incident_state!='Closed')].groupby('number').nth(-1).incident_state.value_counts().to_dict())
S={'FIT':('2016-03-01','2016-04-14'),'VAL':('2016-04-17','2016-04-28'),'TEST':('2016-05-01','2016-06-01')}; X={}
for k,(x,y) in S.items():
    q=L[(L.o>=x)&(L.o<y)]; X[k]=q; print(k,x,y,'n',len(q),'late',int(q.late.sum()),f'{100*q.late.mean():.1f}%','unlabelled dropped',int(((e.o>=x)&(e.o<y)&e.r.isna()).sum()))
T=X['TEST'].copy(); T['day']=(T.o+pd.Timedelta(hours=4)).dt.date; wd=T[pd.to_datetime(T.day).dt.weekday<5]; n=wd.groupby('day').agg(n=('late','size'),late=('late','sum'))
print('test weekdays',len(n),'min/median/max eligible',n.n.min(),n.n.median(),n.n.max(),'days with <50',int((n.n<50).sum()),'prevalence weekdays',round(wd.late.mean(),4),'perfect P@50',round((np.minimum(n.late,50)/np.minimum(n.n,50)).mean(),4),'recall ceiling@50',round(np.minimum(n.late,50).sum()/n.late.sum(),4))
print('test priority',T.priority.value_counts().to_dict(),'late by priority',T.groupby('priority').late.mean().round(3).to_dict())
for c in ('category','subcategory','location','assignment_group','u_symptom','contact_type','caller_id'):
    print(c,'levels FIT',X['FIT'][c].nunique(),'missing TEST %.1f%%'%(100*T[c].isna().mean()),'unseen in TEST %.1f%%'%(100*(T[c].notna()&~T[c].isin(X['FIT'][c])).mean()))
cs=['category','subcategory','location','assignment_group','u_symptom','contact_type','priority','impact','urgency']
k=lambda q:q[cs].astype(str).agg('|'.join,axis=1); print('TEST rows with a FIT twin on',len(cs),'static fields %.1f%%'%(100*k(T).isin(set(k(X['FIT']))).mean()))
gs=X['FIT'].assignment_group.value_counts(); sz=T.assignment_group.map(gs).fillna(0); print('TEST rows by FIT group size <=50 / 51-300 / >300',[int(((sz<=50)).sum()),int(((sz>50)&(sz<=300)).sum()),int((sz>300).sum())])
p=T.late.mean(); m=int(np.minimum(n.n,50).sum()); print('picks at 50/day',m,'SE of P@50 at 0.55, picks independent',round(math.sqrt(.55*.45/m),4),'-> smallest detectable gain vs a fixed value, 80% power, two-sided 5%',round(2.8*math.sqrt(.55*.45/m),4))
print('## 4. Fatimah population under corrected splits')
q=d[d.resolved_at.notna()&d.closed_at.notna()].copy(); q['y']=(q.closed_at<=q.resolved_at).astype(int); i=q.groupby('number').agg(o=('opened_at','first'),c=('closed_at','first'),y=('y','first'),n=('y','size'))
cut=pd.Timestamp('2016-05-01'); 
for n_,s in (('train opened<1 May and closed<1 May',i[(i.o<cut)&(i.c<cut)]),('dropped, closed later',i[(i.o<cut)&(i.c>=cut)]),('test opened in May',i[(i.o>=cut)&(i.o<'2016-06-01')])): print(n_,'incidents',len(s),'positive',int(s.y.sum()),'rows',int(s.n.sum()),'positive rows',int(s.n[s.y==1].sum()))
from math import comb
print('## 5. Sinkron'); c=d[d.incident_state=='Closed'].drop_duplicates('number',keep='last'); h=(c.closed_at-c.opened_at).dt.total_seconds()/3600; c=c[h>0]; h=h[h>0]
print('rows',len(c),'SD target h',round(h.std(ddof=0),1),'MAE of median predictor',round((h-h.median()).abs().mean(),1),'implied test SD from published RMSE and R2=0.98:',round(69.8/math.sqrt(.02),1),'R2 in [.975,.985]:',round(69.8/math.sqrt(.025),1),round(69.8/math.sqrt(.015),1))
print('sys_updated_at minus closed_at on closed row, h',((c.sys_updated_at-c.closed_at).dt.total_seconds()/3600).describe(percentiles=[.05,.5,.95]).round(2).to_dict())
fl=lambda x:x.dt.floor('h'); z=(fl(c.closed_at)-fl(c.opened_at)).dt.total_seconds()/3600; print('arithmetic from year/month/day/hour parts only: MAE',round((z-h).abs().mean(),3),'RMSE',round(math.sqrt(((z-h)**2).mean()),3))
tr=c[(c.opened_at<cut)&(c.closed_at<cut)]; te=c[(c.opened_at>=cut)&(c.opened_at<'2016-06-01')]; print('time split train',len(tr),'dropped not yet closed',int(((c.opened_at<cut)&(c.closed_at>=cut)).sum()),'test',len(te))
print('## 6. P@50 population used in the protocol: opened in May, prediction time on a May weekday')
v=wd[pd.to_datetime(wd.day)<'2016-06-01']; m=v.groupby('day').agg(n=('late','size'),late=('late','sum'))
print('days',len(m),'incidents',len(v),'late',int(v.late.sum()),f'random {v.late.mean():.4f}','picks',int(np.minimum(m.n,50).sum()),'recall ceiling@50',round(np.minimum(m.late,50).sum()/m.late.sum(),4),'perfect P@50 pooled',round(np.minimum(m.late,50).sum()/np.minimum(m.n,50).sum(),4),'days with <50',int((m.n<50).sum()))
old=v.sort_values(['priority','o']).groupby('day').head(50); print('current rule (priority, then opened first): hits',int(old.late.sum()),'of',len(old),round(old.late.mean(),4))
print('## 7. tuning folds inside FIT (train end + 72 h = validation start)')
for x,y,z_ in (('2016-03-17','2016-03-20','2016-03-27'),('2016-03-24','2016-03-27','2016-04-03'),('2016-03-31','2016-04-03','2016-04-14')):
    A=L[(L.o>='2016-03-01')&(L.o<x)]; B=L[(L.o>=y)&(L.o<z_)]; print('train <',x,len(A),round(A.late.mean(),3),'| valid',y,z_,len(B),round(B.late.mean(),3))
