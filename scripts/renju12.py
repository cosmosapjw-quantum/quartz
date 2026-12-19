"""Observe the original test's final counters without changing the tested function."""
import sys,runpy,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
fn=runpy.run_path('tests/test_adversarial_audit_20261213.py')['test_rapfi_yxshowforbid_dense_board_parity']
stats={}
def record(frame,event,arg):
    if event=='return' and frame.f_code is fn.__code__:
        d=frame.f_locals
        stats.update(boards=len(d['boards']),positions=hashlib.sha256(json.dumps(d['boards']).encode()).hexdigest(),mismatches=d['mismatches'],empty=d['total_empty'],forbidden=d['total_forbids'])
sys.setprofile(record)
try:fn()
finally:sys.setprofile(None)
assert stats['boards']==305 and not stats['mismatches']
Path(sys.argv[1]).write_text(json.dumps(stats))
