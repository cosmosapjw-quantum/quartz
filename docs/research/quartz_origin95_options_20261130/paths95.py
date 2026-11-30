from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/'quartz_origin95_options_run_20261130'
P94=D.parent/'quartz_origin94_frg_20261130';P92=D.parent/'quartz_origin92_sequential_20261130'
sys.path.insert(0,str(P94))
from paths94 import T as T94,family
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);assert not p.exists(),p
 p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
NATIVE=T94/'mcts_frozen93'
