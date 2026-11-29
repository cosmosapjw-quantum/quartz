"""Full chooser replay plus observed paired shared-history phenotypes.
No outcome or timing refits; do not interpret finite trace matches as global equivalence.
"""
from plan77 import D,P,read,sha
from policy77 import choose,b
import gzip,json,math,collections
def equal(a,b):
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 if isinstance(a,float):return isinstance(b,(float,int)) and math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-10)
 return a==b
def main():
 plan=read(D/'PLAN77.json');lock=read(D/'DEV_LOCK.json');doc=read(P.parent/'quartz_origin75_typed_20261129'/'MODEL.json')['O73'];ref=read(P/'REFERENCE.json')['features'];joint=read(D/'ARCHIVE77.json')['rank_reference']
 checks=0;stats=collections.defaultdict(collections.Counter)
 pairs=[(a,'ADD') for a in ('AND','OR','XOR')]+[('REVIVE_G0_00','LOW_G0_00'),('REVIVE_G0_04','LOW_G0_04'),('PARENT','U8'),('ADD','PARENT')]
 for f in lock['files']:
  path=D/f['file'];assert sha(path)==f['sha256']
  with gzip.open(path,'rt') as fh:
   for line in fh:
    ep=json.loads(line);obs={}
    for a,g in ep.items():
     lam=.5;obs[a]={}
     for r in g['rows']:
      if 'budget77' not in r:continue
      z=r['budget77'];pre=r['resident76']['prefix'];d=choose(pre,doc,ref,joint,plan['arms'][a],lam)
      assert equal(d,z['decision']), (a,g['seed'],g['job']['id'],r['history'])
      assert b.readout(r,d)==z['chosen']==r['played'];lam=b.update(b.config(plan['arms'][a]['genes'],8,plan['arms'][a]['adaptive']),lam,r['visits']);assert equal(lam,z['next_price'])
      obs[a][tuple(r['history'])]=(d['visits'],r['played'],r['resident76']['paths'],d['price']);checks+=1
    for a,c in pairs:
     t=stats[a+'/'+c];t['episodes']+=1;t['equal_score']+=ep[a]['score2']==ep[c]['score2'];t['equal_trajectory']+=ep[a]['history']==ep[c]['history']
     for h in obs[a].keys()&obs[c].keys():
      x,y=obs[a][h],obs[c][h];t['shared']+=1;t['cap_different']+=x[0]!=y[0];t['move_different']+=x[1]!=y[1];t['path_different']+=x[2]!=y[2];t['price_different']+=x[3]!=y[3]
      if x[3]==y[3]:t['shared_price']+=1;t['same_price_cap_different']+=x[0]!=y[0];t['same_price_move_different']+=x[1]!=y[1]
 assert checks==974
 o=dict(full_chooser_readout_replay=checks,pairs={k:dict(v) for k,v in stats.items()},scope='observed matched board histories within episode, including price-history differences; not global equivalence')
 (D/'REPLAY77.json').write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
 print(json.dumps(o,indent=2,sort_keys=True))
if __name__=='__main__':main()
