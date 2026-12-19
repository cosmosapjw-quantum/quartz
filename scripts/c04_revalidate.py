"""Evidence inheritance is limited to exact inputs independent of the new deployment panel."""
import sys,hashlib,json,subprocess
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
e=Path('../quartz_v12_convergence_evidence_20261215/runs/v12conv')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
node=sys.argv[1]
out=t/'attempt-5'/node
out.mkdir(exist_ok=True)
v=json.loads((t/'attempt-4/C08/inputs.json').read_text())
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==v['commit']
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'])
assert sha(t/'bins/clean-v12')==v['candidate'] and sha(Path(sys.executable))==v['interpreter']
assert sha(Path('docs/production/PRODUCTION_GATES_SPEC.json'))==v['spec']
for g in ['models','observers']:
    for file,h in v[g].items():assert sha(Path('../quartz_v110_release_20261215_run/assets')/g/file)==h
for name,h in v['evidence'].items():
    if name.startswith('scripts/'):continue
    p=t/name if name.startswith(('restore168/','attempt-')) else Path(name)
    assert sha(p)==h,p
rec={}
for i in {'C04':[1],'C05':[1],'M01':[1],'M02':[1],'M03':[1,4],'C06':[1,2,4],'C07':[2,3,4],'C08':[3,4]}[node]:
    key=Path(f'attempt-{i}')/node
    manifest=e/key/'raw_manifest.sha256'
    lines=manifest.read_text().splitlines()
    for line in lines:
        expected,name=line.split('  ',1)
        assert sha(t/key/name)==expected,(key,name)
    rec[str(key)]=dict(manifest=sha(manifest),count=len(lines))
(out/'bindings.json').write_text(json.dumps(dict(prior=rec,source=v['commit'],candidate=v['candidate'],new_panel=sha(t/'attempt-5/C03/raw/bank.json'),exclusion='No prior deployment verdict inherited. Exact baseline conformance, fixed workload, original negative controls, build and computational traces are unchanged.'),indent=2))
print(node,rec)
