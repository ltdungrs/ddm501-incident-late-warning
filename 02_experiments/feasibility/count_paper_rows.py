import pandas as pd,sys
d=pd.read_csv(sys.argv[1],dtype=str); print(d.shape)
D=lambda c: pd.to_datetime(d[c].where(d[c]!='?'),format='%d/%m/%Y %H:%M')
want=dict(caller_id=3,opened_by=417,sys_created_by=11495,sys_created_at=11495,location=6,category=7,subcategory=8,u_symptom=5839,cmdb_ci=24864,assignment_group=2157,assigned_to=725,problem_id=24538,rfc=24742,vendor=24903,caused_by=24915,closed_code=107,resolved_by=99,resolved_at=99)
cl=d[d.incident_state=='Closed']; print('closed rows',len(cl),'incidents',cl.number.nunique(), 'state never closed',d.number.nunique()-cl.number.nunique())
for n,s in (('first closed',cl.drop_duplicates('number')),('last closed',cl.drop_duplicates('number',keep='last')),('last row',d.drop_duplicates('number',keep='last')),('first row',d.drop_duplicates('number'))):
    m={c:int((s[c]=='?').sum()) for c in want}
    print(n,len(s),'made_sla',s.made_sla.value_counts().to_dict(),'priority',s.priority.value_counts().to_dict(),'impact',s.impact.value_counts().to_dict()); print('  mismatch',{c:(m[c],want[c]) for c in want if m[c]!=want[c]})
s=cl.drop_duplicates('number',keep='last')
h=(pd.to_datetime(s.closed_at,format='%d/%m/%Y %H:%M')-pd.to_datetime(s.opened_at,format='%d/%m/%Y %H:%M')).dt.total_seconds()/3600
print(h.describe(percentiles=[.05,.25,.5,.75,.95,.99]).round(2).to_dict()); print('zero',int((h==0).sum()),'neg',int((h<0).sum()),'<=1h',int((h<=1).sum()),'min pos',h[h>0].min()*60,'max days',h.max()/24)
print(s[s.number.isin(['INC0000045','INC0000047','INC0000057','INC0000060','INC0000062'])][['number','opened_at','closed_at']].to_string())
o=pd.to_datetime(s.opened_at,format='%d/%m/%Y %H:%M'); print('opened month',o.dt.to_period('M').value_counts().sort_index().to_dict())
c=pd.to_datetime(s.closed_at,format='%d/%m/%Y %H:%M'); print('closed month',c.dt.to_period('M').value_counts().sort_index().to_dict())
# Fatimah population
r=(D('closed_at')-D('resolved_at')); e=d[r.notna()].copy(); e['y']=(r[r.notna()].dt.total_seconds()<=0).astype(int)
print('F rows',len(e),'pos',e.y.sum(),'pos incidents',e[e.y==1].number.nunique(),'all incidents',e.number.nunique())
print('y constant within incident',(e.groupby('number').y.nunique()==1).all(), 'opened_at distinct',e.opened_at.nunique(),'incidents sharing opened_at',e.drop_duplicates('number').opened_at.duplicated(keep=False).sum())
pp=e[e.y==1]; print('pos events per incident',pp.groupby('number').size().describe().to_dict()); print('pos by opened month',pd.to_datetime(pp.drop_duplicates('number').opened_at,format='%d/%m/%Y %H:%M').dt.to_period('M').value_counts().sort_index().to_dict())
print('dup rows on 10 features+y', e.duplicated(['reassignment_count','sys_mod_count','opened_at','location','category','subcategory','u_symptom','assignment_group','assigned_to','closed_code','y']).sum())
