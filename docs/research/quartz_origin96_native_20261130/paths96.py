from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin96_native_run_20261130';P95=D.parent/'quartz_origin95_options_20261130'
sys.path.insert(0,str(P95))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);assert not p.exists(),p
 p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
BASE='0d2c8b930c9fca7b9a3cf9d3f32aee7ef58e7fe2'
BR='research/quartz-origin96-native-20261130'
BIN=ROOT.parent/'quartz_multigame_target_20261130/release/mcts_demo'
