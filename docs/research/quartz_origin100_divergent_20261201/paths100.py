from pathlib import Path
import os,sys,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent; ROOT=D.parents[2]; RUN=ROOT.parent/'quartz_origin100_divergent_run_20261201'
BASE='119a0347bcfb96dbf6f814d38ab9e4fa91cfe790'
BR='research/quartz-origin100-divergent-20261201'
BACKUP=Path('/home/cosmosapjw/Dropbox/personal_projects/quartz_origin100_divergent_backups')
P99=D.parent/'quartz_origin99_resident_20261130'
for x in (99,98,97,96,95):
 p=next(D.parent.glob(f'quartz_origin{x}_*'));sys.path.insert(0,str(p))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
