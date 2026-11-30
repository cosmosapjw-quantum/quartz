from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin97_retain_run_20261130';P95=D.parent/'quartz_origin95_options_20261130'
P96=D.parent/'quartz_origin96_native_20261130'
sys.path.insert(0,str(P95));sys.path.insert(0,str(P96))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);assert not p.exists(),p
 p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
BASE='61a37a957f132f1eb4e759e66a83be488ff0c09f'
BR='research/quartz-origin97-retain-20261130'
BIN=ROOT.parent/'quartz_multigame_target_20261130/release/mcts_demo'
