"""Revalidate identical previously closed source evidence. Only the explicit P8 deployment parameter changes."""
from pathlib import Path
import hashlib,subprocess,sys,json
t=Path(str(Path.cwd())+'_run')
e=Path('../quartz_v12_convergence_evidence_20261215/runs/v12conv')
node=sys.argv[1]
assert node in ['C06','C07']
out=t/'attempt-4'/node
out.mkdir(exist_ok=True)
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
prior=t/'attempt-3/C08'
inputs=json.loads((prior/'inputs.json').read_text())
assert inputs['commit']==git('rev-parse','HEAD') and inputs['tree']==git('rev-parse','HEAD^{tree}') and not git('status','--porcelain','--untracked-files=no')
assert sha(t/'bins/clean-v12')==inputs['candidate']
assert sha(Path('docs/production/PRODUCTION_GATES_SPEC.json'))==inputs['spec']
assert sha(Path(sys.executable))==inputs['interpreter']
for group in ['models','observers']:
 for k,v in inputs[group].items():assert sha(Path('../quartz_v110_release_20261215_run/assets')/group/k)==v
for k,v in inputs['evidence'].items():
 if k.startswith('scripts/c08'):continue
 path=t/k if k.startswith(('restore168/','attempt-')) else Path(k)
 assert sha(path)==v,k
record={}
for attempt in ([1,2] if node=='C06' else [2,3]):
 rel=Path(f'attempt-{attempt}')/node
 manifest=e/rel/'raw_manifest.sha256'
 lines=manifest.read_text().splitlines()
 for l in lines:
    expected,name=l.split('  ',1)
    assert sha(t/rel/name)==expected,name
 record[str(rel)]=dict(count=len(lines),manifest=sha(manifest),receipt=sha(t/rel/'receipt.json'))
assert json.loads((t/'attempt-4/M03/ablation.json').read_text())['selected']
r=dict(source=inputs['commit'],clean=inputs['candidate'],inherited=record,P8='Only an explicit deployment argument to wall request mode. No changes to binaries, source, defaults, model, observer, virtual workload or legacy protocol. Re-run wall tests on fresh seeds.',ablation=sha(t/'attempt-4/M03/ablation.json'),release=False)
(out/('regression.json' if node=='C06' else 'semantic.json')).write_text(json.dumps(r,indent=2))
print(record)
