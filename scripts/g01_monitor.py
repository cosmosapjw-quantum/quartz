"""Only record device occupancy, load, elapsed time and completed lane names. No scores."""
import subprocess,time,json,os,sys
from pathlib import Path
d=Path(sys.argv[1])
with (d/'raw/host.jsonl').open('a',buffering=1) as f:
    while not (d/'raw/end-monitor').exists():
        ts=time.time()
        def gpu(fields):
            return subprocess.run(['nvidia-smi','--query-'+fields,'--format=csv,noheader,nounits'],timeout=10,text=True,capture_output=True,check=True).stdout.splitlines()
        print(json.dumps(dict(utc_ns=time.time_ns(),load=os.getloadavg(),gpu=gpu('gpu=temperature.gpu,memory.used,utilization.gpu'),clients=gpu('compute-apps=pid,used_memory'),completed=[str(p.parent.relative_to(d)) for p in d.glob('raw/*/*/done')])),file=f)
        if (d/'raw/suites/control6/done').exists():break
        time.sleep(max(0,5-time.time()+ts))
