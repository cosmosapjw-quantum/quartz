from paths98 import *
from collect98 import setup
from candidates98 import challenger
from data95 import lines,write_lines
from audit95 import verify_game,verify_fixed
from intake97 import rap_cont
import collections as C,statistics
def main():
 p,m,rp,hm=setup();l=read(D/'DEV_LOCK98.json');assert l['plan']==sha(D/'PLAN98.json') and l['source']==sha(D/'collect98.py')
 nn=[];ct=C.Counter();fam=C.defaultdict(lambda:dict(n=0,a=0.,b=0.));ac=C.Counter()
 for f in l['files']:
  src=RUN/f['file'];assert sha(src)==f['sha256']
  for e in lines(src):
   j=e['job'];c=e['color']
   if f['lane']=='NN':
    verify_game(e['game'],'NN',m,ct)
    own=[r for r in e['game']['rows'] if r['side']==c];elig=[r for r in own if r['calls'] and r['cap']==0]
    assert [r['history'] for r in elig]==[z['history'] for z in e['roots']]
    for z,r in zip(e['roots'],elig):
     b=z['base'];a=z['challenger'];assert b==r['move'] and a==challenger(z['snapshot'],b)
     assert set(map(int,z['labels']))=={b,z['prior']}|({a} if a is not None else set())
     for v,g in z['cont'].items():
      verify_fixed(g,z['history'],int(v),c,ct);assert z['labels'][v]==[g['payoff'],g['own_nn']]
     ct['calls']+=r['calls']
     if a is not None:
      va=z['labels'][str(a)];vb=z['labels'][str(b)];dy=va[0]-vb[0];dc=va[1]-vb[1];u=dy-.01*dc
      ct['challengers']+=1;ct['better']+=u>0;ct['worse']+=u<0;ct['payoff_better']+=dy>0
     nn.append({k:v for k,v in z.items() if k!='cont'})
   else:
    fkey=j['family'];exp=e['exposure'];fam[fkey]['n']+=len(exp);ac['exposures']+=len(exp)
    assert {tuple(z['history']) for z in e['rows']}=={tuple(z['history']) for z in exp if z['admitted']}
    for z in e['rows']:
     assert z['net96']==z['q96'][0]-.002*z['q96'][1] and z['net64']==z['q64'][0]-.002*z['q64'][1]
     if z['a']!=z['b']:
      rap_cont(z['cont0'],z['history'],z['a'],c);rap_cont(z['cont1'],z['history'],z['b'],c)
      assert z['q64']==[z['cont1']['payoff']-z['cont0']['payoff'],z['root']+z['cont1']['actor_nn']-z['cont0']['actor_nn']]
      ac['calls']+=z['cont0']['nn']+z['cont1']['nn'];ac['changed']+=1
      ac['sign_changed']+=int((z['net96']>0)!=(z['net64']>0))
     else:assert z['q96']==z['q64']==[0,z['root']]
     fam[fkey]['a']+=z['net96']/z['prob'];fam[fkey]['b']+=z['net64']/z['prob'];ac['pairs']+=1
 assert ct['calls']==l['counts']['NN']['calls'] and ac['calls']==l['counts']['ALIGN']['calls']
 assert len(nn)==l['counts']['NN']['eligible'] and ct['challengers']==l['counts']['NN']['challenger']
 f={k:dict(n=z['n'],q96=z['a']/z['n'],q64=z['b']/z['n']) for k,z in fam.items() if z['n']}
 write_lines(RUN/'NN98.jsonl.gz',nn)
 dump(D/'INTAKE98.json',dict(nn=dict(ct),align=dict(ac),nn_data=sha(RUN/'NN98.jsonl.gz'),align_family=f,align_mean96=statistics.mean(z['q96'] for z in f.values()),align_mean64=statistics.mean(z['q64'] for z in f.values()),lock=sha(D/'DEV_LOCK98.json')))
 print(read(D/'INTAKE98.json'),flush=True)
if __name__=='__main__':main()
