from paths103 import *
import subprocess
def cp(stage,note,refs):subprocess.run(['python3',str(D/'checkpoint103.py'),stage,note,*refs],cwd=ROOT,check=True)
notes=[
('R01','Frozen Origin102 parent, k0 only anchored intervention; same evaluator, 10+10; serial native subagent unavailable','HISTORY103.json TRAIN_PLAN103.json'),
('R02','Verified origin blobs, reused hashed raw102 stops, primary source metareasoning and policy improvement plus inherited KG','HISTORY103.json TRAIN_PLAN103.json THEORY103.md'),
('R03','Separate current parent costs, fixed continuation utility, asymmetric anchored pair and model guarantees','THEORY103.md'),
('R04','Constructed anchored positive-part, prior switch, DIFF/FULL covariance and H50 sequential mutations','THEORY103.md'),
('R05','Derived conditional positive-part gain, finite-horizon telescoping, Schur mode decomposition and bounded suffix certificate','THEORY103.md'),
('R06','Checked signs, tie, s=0, asymmetric coupling and cost accounting; independent code/CAS, no native reviewer','THEORY103.md THEORY_CHECK103.json'),
('R07','Executed positive-part quadrature, 5000 Schur cases and 8 policy telescoping checks','theory_check103.py THEORY_CHECK103.json'),
('R08','Select anchored paired real observations plus H50 certificate; preserve inherited masses, no new outcomes yet','THEORY103.md'),
('R09','Runtime: parent exact no-buy, k0 pair validation, fixed/price-gated differential and full posterior; continuation training and frozen fresh families','THEORY103.md TRAIN_PLAN103.json'),
('R10','Theory closed in stated model; actual code, training, prospective games remain C stages','THEORY103.md THEORY_CHECK103.json')]
for s,n,r in notes:cp(s,n,r.split())
