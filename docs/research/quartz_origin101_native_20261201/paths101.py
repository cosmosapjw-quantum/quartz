from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",QUARTZ_NO_COMPILE="1")
D=Path(__file__).resolve().parent;ROOT=D.parents[2]
RUN=ROOT.parent/"quartz_origin101_native_run_20261201"
BASE="409efc35a4dbc7f94d221257ab9b6cf9c580d779"
BR="research/quartz-origin101-native-20261201"
BACKUP=Path("/home/cosmosapjw/Dropbox/personal_projects/quartz_origin101_native_backups")
P100=D.parent/"quartz_origin100_divergent_20261201"
for x in (100,99,98,97,96,95):
 p=next(D.parent.glob(f"quartz_origin{x}_*"));sys.path.insert(0,str(p))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")
