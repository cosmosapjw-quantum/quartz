"""Record semantic and execution inputs separately, including the tools used to reconstruct raw rows."""
import hashlib,subprocess,json,sys,os
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
t=Path(str(Path.cwd())+'_run')
u=Path('../quartz_v110_release_20261215_run')
z=t/'attempt-7/C08'
models={p.name:sha(p) for p in (u/'assets/models').glob('fit*.pt')}
obs={p.name:sha(p) for p in (u/'assets/observers').glob('obs_lofgo_no_*_plastic_ctm.bin')}
assert len(obs)==7 and len(models)==2
spec=sha(Path('docs/production/PRODUCTION_GATES_SPEC.json'))
assert spec=='88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c'
h=git('rev-parse','HEAD')
assert h=='2cf67f9b14be72e47a03e8064bb44ad38b49ecad' and not git('status','--porcelain','--untracked-files=all','--','src/games')
assert not git('diff','--name-only','aa2e1332','HEAD','--','src/games')
assert not git('status','--porcelain','--untracked-files=no')
files=[Path(p) for p in ['tools/release/run_v12.sh','tools/release/v12_evidence.py','tools/release/gpu_ab_v12.py','tools/quartz174/parity.py','Cargo.lock','Cargo.toml']]
files+=list((t/'scripts').glob('rc_*'))+list((t/'scripts').glob('c08*'))+list((t/'scripts').glob('p8*'))+[t/'scripts/c05_schedule.py',t/'attempt-5/C03/raw/bank.json']+list((t/'restore168').glob('*'))+[t/'attempt-1/R01/contract.json',t/'attempt-1/R10/theory.lock.json',t/'attempt-1/C04/run.lock.json',t/'attempt-7/C07/receipt.json',u/'v12/prof/workload_vp.jsonl',z/'design.md']
out=dict(commit=h,tree=git('rev-parse','HEAD^{tree}'),games=git('rev-parse','HEAD:src/games'),spec=spec,models=models,observers=obs,control=sha(next((u/'bins').glob('*e02*'))),candidate=sha(t/'bins/rc-v12'),interpreter=sha(Path(sys.executable)),host_tools={k:sha(Path(subprocess.check_output(['which',k],text=True).strip())) for k in ('perf','nvidia-smi','chrt')},evidence={str(p).replace(str(t)+'/',''):sha(p) for p in files})
(z/'inputs.json').write_text(json.dumps(out,indent=2))
