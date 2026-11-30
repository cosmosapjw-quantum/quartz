from multi98 import *
def main():
 p=read(D/'MULTI_PLAN98.json');j=p['lanes']['hex_rollout']['jobs'][0];h=j['h']
 binary=Path(sys.argv[1])
 with Quartz('hex_rollout',binary) as q:
  b=qarm(q,h,j,'PL32');r=qarm(q,h,j,'T32');d=qarm(q,h,j,'D32')
  assert 'target98' in r,'missing target98 receipt'
  z=r['target98'];v=d['target98']
  assert r['visits']==d['visits']==b['visits'] and z['incumbent']==v['incumbent']==b['move']
  assert z['rival']==v['rival'] and r['calls']==b['calls']+z['extra'] and d['calls']==b['calls']
  assert 0<z['extra']<=6 and d['move']==z['rival']
  print('MULTI_SMOKE',b['move'],r['move'],d['move'],b['calls'],z['extra'])
if __name__=='__main__':main()
