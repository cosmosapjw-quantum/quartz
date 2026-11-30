from pathlib import Path
import os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
D=Path(__file__).resolve().parent;ROOT=D.parents[2];T=ROOT.parent/'quartz_origin94_frg_run_20261130';P93=D.parent/'quartz_origin93_retain_20261130';T93=ROOT.parent/'quartz_origin93_retain_run_20261130'
sys.path.insert(0,str(P93))
from paths93 import P92,P91,P90,P89,P88,P87,P86,P85,P84,P83,P82,P81,P80,P78,read,sha,family
sys.path.insert(0,str(D))
