"""Publish exactly one stage; cumulative bundle supersedes only verified same-cycle duplicates."""
import subprocess as sp,pathlib,json,hashlib,sys,os,shutil
D=pathlib.Path(__file__).resolve().parent;ROOT=D.parents[2];B=pathlib.Path.home()/'Dropbox/personal_projects/quartz_origin95_options_backups';BASE='242a9ce3d094dcfb29e0c9a2c054c6393917fb03';BR='research/quartz-origin95-options-20261130'
def cmd(*a):return sp.check_output(a,cwd=ROOT,text=True).strip()
def run(*a):sp.run(a,cwd=ROOT,check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(stage):
 assert cmd('git','branch','--show-current')==BR
 assert (D/'stages'/f'{stage}.md').is_file()
 # Preserve all completed run files, incrementally; copy then hash and atomically replace.
 wd=D/'MATHHARNESS95.json'
 if wd.exists():
  from weights95 import stage as weight_stage,write
  st=json.loads(wd.read_text())
  if stage not in [x['stage'] for x in st['history']]:
   weight_stage(st,stage,'no new admissible phenotype evidence at this stage; carry forward latest weights')
   write(wd,st)
 r=ROOT.parent/'quartz_origin95_options_run_20261130';bd=B/'data';bd.mkdir(exist_ok=True)
 for f in sorted(r.glob('*')):
  if not f.is_file():continue
  q=bd/f.name
  if q.exists() and sha(q)==sha(f):continue
  t=q.with_suffix(q.suffix+'.tmp');shutil.copy2(f,t);assert sha(t)==sha(f);os.replace(t,q)
 run('git','add','--',str(D.relative_to(ROOT)))
 run('git','diff','--cached','--check')
 run('git','commit','-m',f'research(origin95 {stage}): resource-priced option controller')
 c=cmd('git','rev-parse','HEAD')
 run('git','push','origin',f'HEAD:refs/heads/{BR}')
 remote=cmd('git','ls-remote','--heads','origin',BR).split()[0];assert remote==c
 p=B/f'{stage}-{c[:12]}.bundle';run('git','bundle','create',str(p),f'{BASE}..refs/heads/{BR}')
 run('git','bundle','verify',str(p))
 z=dict(stage=stage,commit=c,tree=cmd('git','rev-parse','HEAD^{tree}'),remote=remote,bundle=p.name,sha256=sha(p),base=BASE)
 with (B/'STAGES.jsonl').open('a') as f:f.write(json.dumps(z,sort_keys=True)+'\n')
 old=[x for x in B.glob('*.bundle') if x!=p]
 # Same-cycle cumulative bundles only, prove ancestry and previous backup hash.
 prior={x['bundle']:x for x in map(json.loads,(B/'STAGES.jsonl').read_text().splitlines())}
 for x in old:
  r=prior.get(x.name)
  if r and sha(x)==r['sha256'] and sp.run(['git','merge-base','--is-ancestor',r['commit'],c],cwd=ROOT).returncode==0:
   x.unlink()
 (B/'LATEST.json').write_text(json.dumps(z,indent=2)+'\n')
 print('STAGE_PUBLISHED',stage,c,p.name,flush=True)
if __name__=='__main__':main(sys.argv[1])
