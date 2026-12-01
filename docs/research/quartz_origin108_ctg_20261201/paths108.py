from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",QUARTZ_NO_COMPILE="1")
D=Path(__file__).resolve().parent;ROOT=D.parents[2];RUN=ROOT.parent/"quartz_origin108_ctg_run_20261201";BACKUP=Path.home()/"Dropbox/personal_projects/quartz_origin108_ctg_backups"
BASE="78c1e99902b8cfc15dae0afaaca737a134e456aa";BR="research/quartz-origin108-ctg-20261201"
P105=D.parent/"quartz_origin105_reply_20261201";P103=D.parent/"quartz_origin103_anchor_20261201";P104=D.parent/"quartz_audit104_20261201"
# Original historical Python closure must resolve its original byte-locked worktree.
ORIG=ROOT.parent/"quartz_multigame_decomp_20261130";sys.path.insert(0,str(ORIG/"docs/research/quartz_origin103_anchor_20261201"))
from paths103 import D as _old
P106=D.parent/"quartz_origin106_hurdle_20261201"
sys.path.append(str(P106))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")

P107=D.parent/"quartz_origin107_search_20261201"
sys.path.append(str(P107))
