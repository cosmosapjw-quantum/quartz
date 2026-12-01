from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",QUARTZ_NO_COMPILE="1")
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
RUN=ROOT.parent/"quartz_origin105_reply_run_20261201"
ORIG=ROOT.parent/"quartz_multigame_decomp_20261130"
P103=ORIG/"docs/research/quartz_origin103_anchor_20261201"
sys.path.insert(0,str(P103))
from paths103 import D as _old
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")
