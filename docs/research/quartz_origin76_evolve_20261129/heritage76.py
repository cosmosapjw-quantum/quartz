from plan76 import ROOT,D,sha,read
import json,subprocess,collections
# Index every historical tracked research directory and candidate reports/metrics, without reading huge trajectory shards.
def main():
 files=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only','0a49745436705fe02a89f0804fb1af588b93918a'],text=True).splitlines()
 out=collections.defaultdict(lambda:{'files':0,'sources':[],'evidence':[],'candidate_names':set()})
 for f in files:
  if not f.startswith('docs/research/'):continue
  a=f.split('/');key=a[2];v=out[key];v['files']+=1;p=ROOT/f
  if not p.is_file():continue
  n=p.name
  if n.endswith(('.py','.rs')) and ('test' not in n):v['sources'].append(dict(path=f,sha256=sha(p)))
  if n in ('REPORT.md','ORIGIN_WATCHDOG.md','CONTRACT.md','DERIVATION.md','PLAN.json') or n.endswith(('SUMMARY.json','METRICS.json','FIT.json','RESULTS.json')) or n.startswith(('RESULTS_AND','CLAIM_','DECISION_')):
   v['evidence'].append(dict(path=f,sha256=sha(p)))
   if p.suffix=='.json':
    try:
     q=read(p)
     for k in ('arms','policies','candidates','promotion'):
      x=q.get(k)
      if isinstance(x,dict):v['candidate_names'].update(x)
      elif isinstance(x,list):v['candidate_names'].update(a for a in x if isinstance(a,str))
    except (ValueError,AttributeError,TypeError):pass
 for v in out.values():v['candidate_names']=sorted(v['candidate_names'])
 axes=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted((ROOT/'scripts/idea_foundry').glob('a*.py'))]
 z=dict(parent='0a49745436705fe02a89f0804fb1af588b93918a',research=dict(out),idea_foundry=axes,scope='Complete tracked directory inventory plus named evidence/source references; not full semantic replay of every archived candidate.')
 (D/'HERITAGE.json').write_text(json.dumps(z,sort_keys=True,indent=2)+'\n')
 print('research_dirs',len(out),'tracked_files',sum(v['files'] for v in out.values()),'candidate_names_per_lane',sum(len(v['candidate_names']) for v in out.values()),'foundry_axes',len(axes),'source_refs',sum(len(v['sources']) for v in out.values()))
if __name__=='__main__':main()
