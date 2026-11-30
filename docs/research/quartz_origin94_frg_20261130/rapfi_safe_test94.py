"""Focused request-history ownership regression; synthetic transport, no engine/game."""
from paths94 import *
import rapfi94 as frozen
import rapfi94_safe as safe
import tempfile,json,copy,py_compile

def main():
 before=sha(D/'rapfi94.py');assert before=='e48f8cdc40fa7d5a55da2a0c2705e329a3f617a83afe126d0cc4baa825f5bb80'
 class Transport:
  def request(self,q):
   self.sent=json.loads(json.dumps(q))
   return dict(history=self.sent['history'],best=4,NN_calls=0,visits=0,result=None,cpu_ns=[0,0])
 j=dict(seed=942);h0=[108,109,110,124,140,139];checks={}
 # The original execute function is exercised, with only its downstream scientific audit stubbed.
 old_verify=frozen.verify;new_verify=safe.verify
 try:
  frozen.verify=lambda *a,**k:None;safe.verify=lambda *a,**k:None
  h=h0.copy();s=Transport();r=frozen.execute(s,h,j,True,'Q64');h.append(4)
  checks['red_original_record_alias']=r['request']['history']==h and r['request']['history']!=s.sent['history']
  assert checks['red_original_record_alias']
  h=h0.copy();s=Transport();r=safe.execute(s,h,j,True,'Q64');h.append(4)
  checks['green_snapshot_owns_history']=r['request']['history']==r['receipt']['history']==s.sent['history']==h0
  assert checks['green_snapshot_owns_history'] and r['request']['history'] is not h
 finally:frozen.verify=old_verify;safe.verify=new_verify
 try:safe.context_guard()
 except ValueError:checks['executed_context_rejected']=True
 else:raise AssertionError('executed context accepted')
 try:safe.bind_context(D,T)
 except ValueError:checks['executed_context_binding_rejected']=True
 else:raise AssertionError('executed context binding accepted')
 with tempfile.TemporaryDirectory(prefix='quartz_safe94_test_') as tmp:
  dd=Path(tmp)/'context';tt=Path(tmp)/'run';dd.mkdir();tt.mkdir();safe.bind_context(dd,tt)
  p=read(D/'RAPFI_PLAN94.json')
  try:safe.source_guard(p)
  except ValueError:checks['frozen_old_plan_rejected']=True
  else:raise AssertionError('old plan accepted')
  p.update(source=sha(safe.SOURCE),runner_source=str(safe.SOURCE),run_context=str(tt));safe.source_guard(p);checks['own_source_bound']=True
  p['source']='0'*64
  try:safe.source_guard(p)
  except ValueError:checks['source_mutation_rejected']=True
  else:raise AssertionError('changed source accepted')
  assert list(dd.iterdir())==[] and list(tt.iterdir())==[];checks['no_campaign_outputs']=True
 py_compile.compile(str(D/'rapfi94_safe.py'),doraise=True)
 assert sha(D/'rapfi94.py')==before
 z=dict(status='pass_scoped',checks=checks,executed_runner=before,successor=sha(D/'rapfi94_safe.py'),test=sha(D/'rapfi_safe_test94.py'),scope='actual execute function request ownership under deterministic mocked transport; no NNUE, no games, no plan/model/raw writes; temporary isolated future-context provenance guards',activation='requires fresh explicit --context and --run, own source-bound plan, prepared assets; current Origin94 plan rejected')
 (D/'RAPFI_SAFE_TEST94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('SAFE94',json.dumps(z,sort_keys=True))
if __name__=='__main__':main()
