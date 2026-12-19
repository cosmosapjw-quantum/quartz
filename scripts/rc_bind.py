"""Version-only revalidation on the exact shipping bytes; never admit an old gate decision."""
import sys,hashlib,subprocess,json
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
t=Path(str(Path.cwd())+'_run')
v=t/'attempt-7'
e=Path('../quartz_v12_convergence_evidence_20261215/runs/v12conv')
node=sys.argv[1]
p=v/node
p.mkdir(exist_ok=True)
head=git('rev-parse','HEAD')
assert head=='2cf67f9b14be72e47a03e8064bb44ad38b49ecad'
assert not git('status','--porcelain','--untracked-files=no')
assert not git('diff','aa2e1332','HEAD','--','src/games')
assert not git('diff','a704a52a','HEAD','--','src','tools')
inp=json.loads((t/'attempt-5/C08/inputs.json').read_text())
assert sha(Path('docs/production/PRODUCTION_GATES_SPEC.json'))==inp['spec']
for k in ('models','observers'):
    for name,h in inp[k].items():assert h==sha(Path('../quartz_v110_release_20261215_run/assets')/k/name)
r=json.loads((v/'C01/raw/report.json').read_text())
assert r['commit']==head and r['sha256_a']==r['sha256_b']==sha(t/'bins/rc-v12') and r['absolute_host_paths_in_binary']==0
assert r['sha256_a']!=inp['candidate']
assert subprocess.check_output([t/'bins/rc-v12','--version'],text=True).strip()=='mcts_demo 1.2.0 (quartz server api 1.1)'
prior={}
for n in {'C01':[1],'C02':[1],'C03':[1,5],'C04':[1,5],'C05':[1,5],'M01':[1,5],'M02':[5],'M03':[1,5],'C06':[2,5],'C07':[3,5],'C08':[5],'G01':[5],'G02':[6],'C09':[6]}.get(node,[]):
    rel=Path('attempt-'+str(n))/node
    manifest=e/rel/'raw_manifest.sha256'
    for line in manifest.read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha(t/rel/name)==h,(rel,name)
    prior[str(rel)]=sha(manifest)
out=dict(commit=head,tree=git('rev-parse','HEAD^{tree}'),candidate=r['sha256_a'],previous_research=inp['candidate'],version='1.2.0',api='1.1',control=inp['control'],models=inp['models'],observers=inp['observers'],spec=inp['spec'],python=sha(Path(sys.executable)),source=git('rev-parse','HEAD:src'),tools=git('rev-parse','HEAD:tools'),games=git('rev-parse','HEAD:src/games'),contract=sha(t/'attempt-1/R10/theory.lock.json'),bank=sha(t/'attempt-5/C03/raw/bank.json'),prior_inputs=prior)
(p/'bindings.json').write_text(json.dumps(out,indent=1))
