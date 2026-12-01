from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",QUARTZ_NO_COMPILE="1")
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
RUN=ROOT.parent/"quartz_origin103_anchor_run_20261201"
BASE="99fd200d56ad100252c76d5cbf41c5280e5969d1"
BR="research/quartz-origin103-anchor-20261201"
BACKUP=Path("/home/cosmosapjw/Dropbox/personal_projects/quartz_origin103_anchor_backups")
P101=D.parent/"quartz_origin101_native_20261201"
P102=D.parent/"quartz_origin102_information_20261201"
for x in (102,101,100,99,98,97,96,95):
 p=next(D.parent.glob(f"quartz_origin{x}_*"));sys.path.insert(0,str(p))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")
