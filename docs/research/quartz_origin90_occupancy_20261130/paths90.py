from pathlib import Path
import os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
T=ROOT.parent/'quartz_origin90_occupancy_run_20261130'
P89=D.parent/'quartz_origin89_native_20261130'
sys.path.insert(0,str(P89))
from paths89 import P88,P87,P86,P85,P84,P83,P82,P81,P80,P78,read,sha,family
sys.path.insert(0,str(D))
