"""Take a FIFO slot for one measurement series, respecting running workers."""
from pathlib import Path
import os,sys,time,subprocess
sys.path.insert(0,str(Path.home()/'ctxc/src'))
from ctxc.gpu_queue import GpuQueue,GpuLock
lock=GpuLock()
owner=f'quartz-v12-fifo-{os.getpid()}'
def ctxc(sub):subprocess.run(['ctxc','cycle',sub,owner],check=True)
def free():
    return not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
ctxc('gpu-on')
try:
    assert GpuQueue(lock).acquire(timeout=3600),'queue timeout'
    print('FIFO admitted',time.time(),flush=True)
    for _ in range(240):
        if free():break
        time.sleep(3)
    assert free(),'other research active'
    subprocess.run(sys.argv[1:],check=True)
finally:
    lock.release()
    ctxc('gpu-off')
