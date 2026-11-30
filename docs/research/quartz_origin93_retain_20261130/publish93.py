import pathlib,subprocess,json,hashlib,datetime,sys
D=pathlib.Path(__file__).resolve().parent; R=D.parents[2]
B=pathlib.Path.home()/'Dropbox/personal_projects/quartz_origin93_retain_backups'
BASE='6142f43af1b7fa983c7aef98ba708223e698017d'
BR='research/quartz-origin93-retain-20261130'
def git(*a):return subprocess.check_output(['git','-C',str(R),*a],text=True).strip()
def run(*a):subprocess.run(a,cwd=R,check=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def publish(stage,files):
 assert git('branch','--show-current')==BR
 B.mkdir(exist_ok=True); f=[str(D/'stages'/f'{stage}.md'),*map(str,files)]
 assert all(pathlib.Path(p).resolve().is_relative_to(D) or pathlib.Path(p).resolve() in {R/'quartz/eval_runtime.py',R/'tests/test_eval_identity82.py',R/'src/mcts_server/k47_nn.rs',R/'src/mcts_server.rs',R/'src/mcts_server/geom89.rs',R/'src/mcts_server/geom89_coeff.rs',R/'src/mcts_server/teacher91_coeff.rs',R/'src/mcts_server/action_readout84.rs',R/'src/mcts_server/rapfi_k36.rs'} for p in f)
 parent=git('rev-parse','HEAD')
 run('git','add','--force','--',*f);run('git','diff','--cached','--check')
 run('git','commit','-m',f'research(origin93 {stage}): conditional retention')
 head=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
 p=B/f'{stage}-{head[:12]}.bundle'
 run('git','bundle','create',str(p),f'{BASE}..refs/heads/{BR}')
 run('git','bundle','verify',str(p)); assert git('bundle','list-heads',str(p)).split()[0]==head
 run('git','push','origin',f'HEAD:refs/heads/{BR}')
 remote=git('ls-remote','origin',f'refs/heads/{BR}').split()[0];assert head==remote
 rec=dict(stage=stage,head=head,parent=parent,tree=tree,remote=remote,bundle=p.name,sha256=sha(p),bytes=p.stat().st_size,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 latest=B/'LATEST.json';old=json.loads(latest.read_text()) if latest.exists() else None
 with (B/'STAGE_RECEIPTS.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 tmp=B/'LATEST.tmp';tmp.write_text(json.dumps(rec,indent=2)+'\n');tmp.replace(latest)
 if old:
  prev=B/old['bundle'];assert prev.parent==B and prev.is_file() and sha(prev)==old['sha256']
  assert git('merge-base',old['head'],head)==old['head']
  prev.unlink()
  with (B/'CLEANUP.jsonl').open('a') as f:f.write(json.dumps(dict(removed=prev.name,sha256=old['sha256'],superseding=p.name))+'\n')
 print('RECEIPT',stage,head,rec['sha256'],flush=True)
if __name__=='__main__':publish(sys.argv[1],[pathlib.Path(p).resolve() for p in sys.argv[2:]])
