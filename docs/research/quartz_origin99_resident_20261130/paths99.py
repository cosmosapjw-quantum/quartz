from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin99_resident_run_20261130';P95=D.parent/'quartz_origin95_options_20261130'
P96=D.parent/'quartz_origin96_native_20261130'
sys.path.insert(0,str(P95));sys.path.insert(0,str(P96))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);assert not p.exists(),p
 p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
BASE='a97835f578ce60494c266bd674767c08be483ce9'
BR='research/quartz-origin99-resident-20261130'
BIN=ROOT.parent/'quartz_multigame_target_20261130/release/mcts_demo'

P97=D.parent/'quartz_origin97_retain_20261130'
sys.path.insert(0,str(P97))

P98=D.parent/'quartz_origin98_target_20261130'
sys.path.insert(0,str(P98))
