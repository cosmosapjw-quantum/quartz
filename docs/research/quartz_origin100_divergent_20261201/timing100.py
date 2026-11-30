"""Serial matched-state timing. Plan only until parent launch after both arenas."""
from paths100 import *
import argparse,collections as C,gzip,random,select,statistics as S,subprocess,time
import live95 as old,resident99,verify100,multi100
PLAN=D/"TIMING_PLAN100.json";FREEZE=D/"TIMING_FREEZE100.json";RAW=RUN/"TIMING100.jsonl.gz"
RAP=RUN/"mcts_native100";MULTI=RUN/"quartz_multigame_resident100"
ARMS=("FULL99","LEAN100");METRICS=("total_cpu_ns","python_cpu_ns","native_cpu_ns","external_cpu_ns","wall_ns","response_bytes","request_bytes")
def immutable(p,x):
 p=Path(p);assert not p.exists(),p;write(p,x)
def lines(p):
 with gzip.open(p,"rt") as f:
  for line in f:yield json.loads(line)
