from paths96 import *
from weights96 import checkpoint
import subprocess as sp,shutil
B=Path.home()/'Dropbox/personal_projects/quartz_origin96_native_backups'
def cmd(*a):return sp.check_output(a,cwd=ROOT,text=True).strip()
def run(*a):sp.run(a,cwd=ROOT,check=True)
def main(stage):
 assert cmd('git','branch','--show-current')==BR
 p=D/'stages'/f'{stage}.md';assert p.exists()
 w=read(D/'MATHHARNESS96.json') if (D/'MATHHARNESS96.json').exists() else None
 if not w or '96:'+stage not in [z['stage'] for z in w['history']]:
  checkpoint(stage,'new evidence consumed if present; otherwise numeric weights carried forward, no duplicate credit')
 bd=B/'data';bd.mkdir(exist_ok=True)
 for f in sorted(RUN.glob('*')):
  if not f.is_file():continue
  q=bd/f.name
  if q.exists() and sha(q)==sha(f):continue
  t=q.with_suffix(q.suffix+'.tmp');shutil.copy2(f,t);assert sha(t)==sha(f);os.replace(t,q)
 run('git','add','--',str(D.relative_to(ROOT)))
 run('git','diff','--cached','--check')
 run('git','commit','-m',f'research(origin96 {stage}): native finite options')
 c=cmd('git','rev-parse','HEAD')
 run('git','push','origin',f'HEAD:refs/heads/{BR}')
 remote=cmd('git','ls-remote','--heads','origin',BR).split()[0];assert c==remote
 p=B/f'{stage}-{c[:12]}.bundle'
 run('git','bundle','create',str(p),f'{BASE}..refs/heads/{BR}')
 run('git','bundle','verify',str(p))
 rec=dict(stage=stage,commit=c,tree=cmd('git','rev-parse','HEAD^{tree}'),remote=remote,bundle=p.name,sha256=sha(p),weights=sha(D/'MATHHARNESS96.json'))
 with (B/'STAGES.jsonl').open('a') as f:f.write(json.dumps(rec,sort_keys=True)+'\n')
 old={x['bundle']:x for x in map(json.loads,(B/'STAGES.jsonl').read_text().splitlines())}
 for q in B.glob('*.bundle'):
  if q==p:continue
  z=old.get(q.name)
  if z and sha(q)==z['sha256'] and sp.run(['git','merge-base','--is-ancestor',z['commit'],c],cwd=ROOT).returncode==0:q.unlink()
 (B/'LATEST.json').write_text(json.dumps(rec,indent=2)+'\n')
 print('STAGE',stage,c,flush=True)
if __name__=='__main__':main(sys.argv[1])
