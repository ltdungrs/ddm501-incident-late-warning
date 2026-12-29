import pandas as pd,zipfile,sys,io
z=zipfile.ZipFile(sys.argv[1]); r=z.infolist()[0].filename
d=pd.read_csv(io.BytesIO(z.read(r+'data/travistorrent/travistorrent_100k_all_features.csv')),low_memory=False)
for c in ('build_year','gh_lang','tr_status','build_success'): print(c,d[c].value_counts().to_dict())
print('ym',d.groupby(['build_year','build_month']).size().to_dict())
g=d.groupby('tr_build_id'); print('jobs per build',g.size().describe().round(2).to_dict(),'rows in builds with >1 row',int((g.build_success.transform('size')>1).sum()),'outcome constant within build',bool((g.build_success.nunique()==1).all()))
print('id monotone in file',d.tr_build_id.is_monotonic_increasing,'projects per build max',g.gh_project_name.nunique().max())
print('tr_status==passed equals build_success',((d.tr_status=='passed').astype(int)==d.build_success).mean(), 'dup col',(d.build_success==d['build_success.1']).all())
o=d.sort_values('tr_build_id',kind='stable'); ym=(o.build_year*100+o.build_month); print('ym monotone when sorted by id',ym.is_monotonic_increasing)
c=o.tr_build_id.iloc[80000]; tr=o[o.tr_build_id<c]; te=o[o.tr_build_id>=c]
print('cut build id',c,'train',len(tr),round(tr.build_success.mean(),4),'test',len(te),round(te.build_success.mean(),4),'train ym max',tr[['build_year','build_month']].iloc[-1].tolist(), 'test builds',te.tr_build_id.nunique(),'test rows from unseen projects',round((~te.gh_project_name.isin(tr.gh_project_name)).mean(),3))
P='''git_diff_src_churn gh_diff_files_added gh_diff_files_deleted gh_diff_files_modified gh_diff_src_files gh_diff_doc_files gh_diff_other_files gh_sloc gh_num_commits_on_files_touched code_churn_rate files_changed_total commit_frequency tr_build_number gh_diff_tests_added gh_diff_tests_deleted gh_test_lines_per_kloc gh_test_cases_per_kloc gh_asserts_cases_per_kloc gh_team_size gh_num_commit_comments total_comments comment_density core_team_contribution gh_project_name gh_lang git_branch gh_repo_age gh_repo_num_commits project_maturity_days commit_volume build_hour build_day_of_week build_month build_is_weekend'''.split()
print(len(P),'missing',[c for c in P if c not in d],'constant/empty',[c for c in P if c in d and d[c].nunique()<=1])
print('rows sharing all listed features with another row',round(d.duplicated(P,keep=False).mean(),4))
print('columns',d.shape[1],'projects',d.gh_project_name.nunique())
q=d.groupby('build_success').quality_score.agg(['min','max']); print('quality_score range by outcome',q.to_dict('index'))
